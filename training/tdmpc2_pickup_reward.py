"""Bounded shaping for the original 90-motor-tick unsupported-hold task."""

import math


PICKUP_REWARD_SPEC = {
    "approach_potential_cap": 3.0,
    "approach_range_m": .45,
    "initial_unpaid_hold_ticks": 2,
    "first_hold_credit_end_tick": 12,
    "first_hold_credit_cap": 1.0,
    "full_hold_credit_end_tick": 90,
    "additional_hold_credit_cap": 2.0,
}


class DecisionPickupReward:
    """Pay discounted potential progress and new unsupported-hold milestones."""

    def __init__(self, reset_cube, reset_distance, discount):
        if not 0. < discount <= 1.:
            raise ValueError("The decision discount must be in (0, 1].")
        self.reset_cube = tuple(reset_cube)
        self.discount = discount
        self.potential = self.approach(reset_cube, reset_distance)
        self.paid_hold_credit = 0.

    def approach(self, cube, distance):
        # Positive distance progress cannot come solely from the cube moving
        # toward a static hand from its reset position.
        conservative_distance = distance + math.dist(cube, self.reset_cube)
        cap = PICKUP_REWARD_SPEC["approach_potential_cap"]
        radius = PICKUP_REWARD_SPEC["approach_range_m"]
        return cap * max(0., 1. - conservative_distance / radius)

    def transition(self, cube, distance, longest_hold_ticks):
        potential = self.approach(cube, distance)
        approach = self.discount * potential - self.potential
        self.potential = potential

        spec = PICKUP_REWARD_SPEC
        start = spec["initial_unpaid_hold_ticks"]
        first = spec["first_hold_credit_end_tick"]
        complete = spec["full_hold_credit_end_tick"]
        credit = spec["first_hold_credit_cap"] * min(1., max(0., (longest_hold_ticks - start) / (first - start)))
        credit += spec["additional_hold_credit_cap"] * min(1., max(0., (longest_hold_ticks - first) / (complete - first)))
        assert credit >= self.paid_hold_credit
        lift = credit - self.paid_hold_credit
        self.paid_hold_credit = credit
        return approach, lift
