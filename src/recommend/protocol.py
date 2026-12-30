"""The evaluation protocol every method shares: the splits, the cut-off and the holdout seed."""

from datetime import datetime

SPLIT_DATE = datetime(2011, 10, 1)  # baskets from here on are the test set
VALIDATION_DATE = datetime(2011, 7, 24)  # train baskets from here on are the validation split
TOP_K = 10  # HR@10, MRR@10 and coverage@10 look at this many recommendations
HOLDOUT_SEED = 42  # one seed for every leave-one-out draw, so every method hides the same items
