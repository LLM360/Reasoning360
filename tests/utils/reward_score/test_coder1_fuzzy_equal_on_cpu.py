# Copyright 2025 LLM360 team and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest

from verl.utils.reward_score.coder1 import fuzzy_equal


@pytest.mark.parametrize(
    "actual, expected",
    [
        # integers above 2**53 do not fit in a float, so they used to compare as equal
        ("1000000000000000001", "1000000000000000000"),
        ("9007199254740993", "9007199254740992"),
        # a long string of 0s and 1s that differs in the last bit
        ("1111010010100001110110101110011110110100111100", "1111010010100001110110101110011110110100111101"),
        # the same for decimals and for several tokens on a line
        ("0.12345678901234567891", "0.12345678901234567892"),
        ("1 1000000000000000001", "1 1000000000000000000"),
        # ordinary differences, bigger than the tolerance
        ("1", "2"),
        ("0.5", "0.6"),
    ],
)
def test_different_numbers_do_not_match(actual, expected):
    assert not fuzzy_equal(actual, expected, tolerance=1e-30)


@pytest.mark.parametrize(
    "actual, expected",
    [
        ("1000000000000000001", "1000000000000000000"),
        ("9007199254740993", "9007199254740992"),
        ("1111010010100001110110101110011110110100111100", "1111010010100001110110101110011110110100111101"),
    ],
)
def test_large_integers_that_differ_are_not_equal_with_the_default_tolerance(actual, expected):
    assert not fuzzy_equal(actual, expected)


@pytest.mark.parametrize(
    "actual, expected",
    [
        # exact string match
        ("1000000000000000001", "1000000000000000001"),
        # the same number written differently
        ("007", "7"),
        ("1000000000000000000", "1e18"),
        ("9007199254740992", "9007199254740992.0"),
        ("1.0", "1"),
        ("-0.0", "0"),
        # within the tolerance
        ("0.3000000", "0.30000004"),
        # exactly the tolerance (1e-6) still matches
        ("0.000001", "0"),
        ("3.1415926", "3.14159265"),
        ("0.1 0.2", "0.10000001 0.2"),
        # multiple lines, mixed with text
        ("a 1.0\nb 2", "a 1\nb 2.0000001"),
    ],
)
def test_equal_numbers_still_match(actual, expected):
    assert fuzzy_equal(actual, expected)


@pytest.mark.parametrize(
    "actual, expected",
    [
        ("1", "1.01"),
        ("1.5", "x"),
        ("nan", "NaN"),
        ("inf", "Infinity"),
        ("1 2", "1"),
    ],
)
def test_non_matching_outputs_stay_non_matching(actual, expected):
    assert not fuzzy_equal(actual, expected)


def test_yes_no_is_case_insensitive():
    assert fuzzy_equal("YES", "yes")
    assert not fuzzy_equal("yes", "no")
