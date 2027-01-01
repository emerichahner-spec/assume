import copy

import torch as th
import torch.nn as nn


@th.no_grad()
def create_perturbed_actor(actor, sigma):

    optimizer = getattr(actor, "optimizer", None)

    perturbed_actor = copy.deepcopy(
        actor,
        {id(optimizer): None} if optimizer is not None else {}
    )

    if hasattr(perturbed_actor, "optimizer"):
        del perturbed_actor.optimizer

    perturbed_actor.requires_grad_(False)

    perturbed_actor.eval()

    for module in perturbed_actor.modules():

        if isinstance(module, nn.Linear):

            module.weight.add_(
                th.randn_like(module.weight) * sigma
            )

            if module.bias is not None:

                module.bias.add_(
                    th.randn_like(module.bias) * sigma
                )

    return perturbed_actor

@th.no_grad()
def calculate_action_distance(
    actor,
    perturbed_actor,
    observations
):

    actions = actor(observations)

    perturbed_actions = perturbed_actor(observations)

    difference = actions - perturbed_actions

    squared_difference = difference ** 2

    mean_squared_difference = th.mean(
        squared_difference
    )

    distance = th.sqrt(mean_squared_difference)

    return distance.item()

def adapt_parameter_noise(
    sigma,
    distance,
    desired_distance,
    alpha=1.01
):

    if distance <= desired_distance:

        sigma = sigma * alpha

    else:

        sigma = sigma / alpha

    return sigma