# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Offline fitting; all supervised targets are isolated from online admission."""
from __future__ import annotations

import copy
import math

import numpy as np
import torch

from .adaptation import AdaptationModules, ReferenceTailEngine, coefficient_geometry, true_tail_gradient
from .losses import supervised_loss
from .runtime import progress, seed_for


def train_incumbent(model, factory, protocol, config):
    settings, seed = config["training"], config["protocol"]["seed"]
    history, best, best_loss, stale = [], None, float("inf"), 0
    if settings["train_incumbent"]:
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
        for epoch in range(settings["epochs"]):
            model.train()
            losses = []
            for step in range(settings["steps_per_epoch"]):
                batch = (factory.make(protocol["pools"]["inc_train"]) if factory.bundle.task == "node" else
                         factory.sample(protocol["pools"]["inc_train"], settings["batch_size"],
                                        seed_for(seed, "incumbent", epoch, step)))
                optimizer.zero_grad(set_to_none=True)
                logits = batch.select(model(batch.x, dict(batch.context)))
                loss = supervised_loss(logits, batch.labels, batch.multilabel, batch.mask)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite incumbent fitting loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                model.project_parameters()
                losses.append(float(loss.detach()))
            model.eval()
            validation = (factory.make(protocol["pools"]["inc_valid"]) if factory.bundle.task == "node" else
                          factory.sample(protocol["pools"]["inc_valid"], 4 * settings["batch_size"],
                                         seed_for(seed, "incumbent_validation")))
            with torch.no_grad():
                value = float(supervised_loss(validation.select(model(validation.x, dict(validation.context))),
                                             validation.labels, validation.multilabel, validation.mask))
            history.append({"epoch": epoch, "training_loss": float(np.mean(losses)), "validation_loss": value})
            progress("incumbent", epoch + 1, settings["epochs"], validation_loss=f"{value:.6g}")
            if value < best_loss:
                best_loss, stale = value, 0
                best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            else:
                stale += 1
            if stale >= settings["patience"]:
                break
        if best is None:
            raise RuntimeError("No finite incumbent checkpoint was fitted")
        model.load_state_dict(best)
    model.freeze()
    temperature_report = {"fitted": False, "temperature": float(model.temperature)}
    if settings["fit_temperature"]:
        batch = factory.sample(protocol["pools"]["temperature"], min(512, 4 * settings["batch_size"]),
                               seed_for(seed, "temperature"))
        with torch.no_grad():
            logits = batch.select(model(batch.x, dict(batch.context))).detach() * model.temperature
        log_temperature = torch.nn.Parameter(torch.zeros((), device=logits.device, dtype=torch.float64))
        optimizer = torch.optim.LBFGS([log_temperature], lr=0.2, max_iter=30)
        def closure():
            optimizer.zero_grad()
            temperature = log_temperature.exp().clamp(0.05, 20.0)
            loss = supervised_loss(logits / temperature, batch.labels, batch.multilabel, batch.mask)
            loss.backward()
            return loss
        optimizer.step(closure)
        with torch.no_grad():
            model.temperature.copy_(log_temperature.exp().clamp(0.05, 20.0).to(model.temperature))
        temperature_report = {"fitted": True, "temperature": float(model.temperature), "fitting_items": len(batch.item_ids)}
    return {"history": history, "temperature": temperature_report,
            "train_incumbent": settings["train_incumbent"],
            "validation_item_limit": None if factory.bundle.task == "node" else 4 * settings["batch_size"],
            "training_scope": "registered fitting allocation only"}


def fit_proposal(model, modules, factory, protocol, config):
    settings, seed = config["training"], config["protocol"]["seed"]
    kind = config["adaptation"]["proposal_kind"]
    if kind == "tent":
        return {"kind": "tent", "offline_proposal_updates": 0,
                "note": "Last-four-block BN-affine entropy updates are reset independently for each call"}
    learned = [depth for depth in modules.open_depths if kind == "native" or depth < model.T - 1]
    if not learned:
        return {"kind": "frontier", "offline_proposal_updates": 0,
                "note": "The candidates of the last depth follow from the posterior and the budgets"}
    optimizer = torch.optim.Adam(modules.proposal_parameters(), lr=settings["head_lr"])
    losses = []
    for index in range(settings["proposal_steps"]):
        count = config["protocol"]["query_size"] if factory.bundle.task == "node" else settings["batch_size"]
        batch = factory.sample(protocol["pools"]["fit"], count, seed_for(seed, "proposal", index))
        context = dict(batch.context)
        with torch.no_grad():
            state = model.encode(batch.x, context)
        optimizer.zero_grad(set_to_none=True)
        for depth in range(model.T):
            state = model.transition(state, depth, context)
            if depth in learned:
                candidates = modules.depths[str(depth)].candidates(state, context, config["adaptation"]["row_trim"])
                state = state + 0.5 * candidates.sum(dim=0)
        logits = batch.select(model.logits(state, context))
        loss = supervised_loss(logits, batch.labels, batch.multilabel, batch.mask)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite proposal warm-start loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(modules.proposal_parameters()), 5.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        progress("proposal", index + 1, settings["proposal_steps"], loss=f"{losses[-1]:.6g}")
    return {"kind": kind, "steps": len(losses), "losses": losses,
            "scheme": "supervised_raw_proposal_warm_start"}


def _fitting_batch(factory, protocol, config, stage, index):
    count = config["protocol"]["query_size"] if factory.bundle.task == "node" else config["training"]["batch_size"]
    return factory.sample(protocol["pools"]["fit"], count, seed_for(config["protocol"]["seed"], stage, index))


def fit_posterior(model, modules, factory, protocol, config):
    """Label probabilities read off the finished reference pass; RTT and the one-pass corrector share them."""
    settings = config["training"]
    optimizer = torch.optim.Adam(modules.corrector.parameters(), lr=settings["head_lr"])
    engine = ReferenceTailEngine(model, modules, config["adaptation"])
    losses = []
    for index in range(settings["head_steps"]):
        batch = _fitting_batch(factory, protocol, config, "posterior", index)
        reference = engine.reference(batch)
        loss = supervised_loss(modules.posterior_logits(reference.embedding, reference.logits),
                               batch.labels, batch.multilabel, batch.mask)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite posterior fitting loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(modules.corrector.parameters()), 5.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        progress("posterior", index + 1, settings["head_steps"], loss=f"{losses[-1]:.6g}")
    return {"steps": len(losses), "losses": losses}


def slope_error(candidates, field, variance, target, role, roles, units):
    """The error of the slopes that admission meets, and its covariance, in natural coordinates.

    Admission adds the slopes of all rows of a role. Errors that rows share do not average
    out in these sums, so the variances are fitted to the errors of the sums. In the
    coordinates used here every physical direction has unit length.
    """
    estimated, covariance, gram = coefficient_geometry(candidates, field, variance, role, roles)
    with torch.no_grad():
        actual, _, _ = coefficient_geometry(candidates, target, variance, role, roles)
        values, vectors = torch.linalg.eigh((gram + gram.T) / 2)
        active = values > values.max() * 1e-10
        whiten = vectors[:, active] / values[active].sqrt() * units
        error = whiten.T @ (actual - estimated)
    return error, whiten.T @ covariance @ whiten


def slope_error_likelihood(error, covariance):
    """Gaussian negative log-likelihood per coordinate, without its constant."""
    if not len(error):
        return covariance.sum()
    factor = torch.linalg.cholesky((covariance + covariance.T) / 2 + 1e-12 * torch.eye(len(error)).to(covariance))
    scaled = torch.linalg.solve_triangular(factor, error[:, None], upper=False)
    return 0.5 * scaled.square().mean() + factor.diagonal().log().mean()


def fit_heads(model, modules, factory, protocol, config):
    """Slope uncertainty of every open depth, on the states that the executed policy visits."""
    settings, adaptation = config["training"], config["adaptation"]
    parameters = list(modules.head_parameters())
    optimizer = torch.optim.Adam(parameters, lr=settings["head_lr"])
    engine = ReferenceTailEngine(model, modules, adaptation)
    radii = {depth: adaptation["kappa_train"] for depth in modules.open_depths}
    losses = []
    for index in range(settings["head_steps"]):
        batch = _fitting_batch(factory, protocol, config, "heads", index)
        optimizer.zero_grad(set_to_none=True)
        total = []

        def learn(state, depth, context):
            target = true_tail_gradient(model, batch, state, depth + 1, context)
            def error_and_covariance():
                candidates, field, variance, role = engine.slope_inputs(batch, state, depth, context)
                return slope_error(candidates, field, variance, target, role, adaptation["roles"], batch.units)

            if index == 0:                                  # start at the size of the first errors
                with torch.no_grad():
                    error, _ = error_and_covariance()
                    modules.depths[str(depth)].start_variance(float(error.square().mean()) if len(error) else 1.0)
            with torch.enable_grad():
                loss = slope_error_likelihood(*error_and_covariance())
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite admission-head fitting loss")
                loss.backward()
            total.append(float(loss.detach()))

        engine.serve(batch.unlabeled(), radii, observer=learn)
        torch.nn.utils.clip_grad_norm_(parameters, 5.0)
        optimizer.step()
        losses.append(sum(total) / len(total))
        progress("admission_heads", index + 1, settings["head_steps"], loss=f"{losses[-1]:.6g}")
    return {"steps": len(losses), "losses": losses,
            "scheme": "covariance of the slope errors on executed trajectories, every open depth in every step; "
                      "no implicit KKT differentiation"}


def fit_adaptation(model, factory, protocol, config):
    modules = AdaptationModules(model, config["adaptation"], seed=config["protocol"]["seed"]).to(factory.device)
    if not modules.open_depths:
        raise ValueError("At least one valid open depth is required")
    proposal = fit_proposal(model, modules, factory, protocol, config)
    posterior = fit_posterior(model, modules, factory, protocol, config)
    heads = fit_heads(model, modules, factory, protocol, config)
    modules.eval()
    for parameter in modules.parameters():
        parameter.requires_grad_(False)
    return modules, {"proposal": proposal, "posterior": posterior, "heads": heads, "capacity": modules.capacity}
