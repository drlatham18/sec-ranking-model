import pathlib
import sys
import unittest
from unittest.mock import patch

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import schedule_data


def cfbd_game(i, week, home, away, hp, ap, completed=True):
    return dict(id=i, week=week, start_date="2026-09-05", home_team=home,
                away_team=away, completed=completed, home_points=hp, away_points=ap,
                home_conference="SEC", away_conference="SEC",
                neutral_site=False, conference_game=True)


def frame(rows):
    return pd.DataFrame([dict(id=str(i), week=w, start_date="2026-09-05",
                              home_team=h, away_team=a, home_conference="SEC",
                              away_conference="SEC", home_points=hp, away_points=ap,
                              completed=c, neutral=False, conference_game=True)
                         for i, w, h, a, hp, ap, c in rows])


class ScorelessGuardTests(unittest.TestCase):
    def test_a_completed_game_with_no_score_is_treated_as_not_played(self):
        data = [cfbd_game(1, 1, "Georgia", "Clemson", 30, 10),
                cfbd_game(2, 1, "LSU", "Tulane", None, None)]   # cancelled, still "completed"
        with patch.object(schedule_data.BD, "safe", return_value=data):
            out, _ = schedule_data.fetch_schedule(2026, "cfbd")
        self.assertTrue(bool(out[out.id == "1"].completed.iloc[0]))
        self.assertFalse(bool(out[out.id == "2"].completed.iloc[0]))

    def test_a_feed_full_of_scoreless_finals_still_fails_loudly(self):
        data = [cfbd_game(i, 1, "H%d" % i, "A%d" % i, None, None) for i in range(40)]
        with patch.object(schedule_data.BD, "safe", return_value=data):
            with self.assertRaises(ValueError) as caught:
                schedule_data.fetch_schedule(2026, "cfbd")
        self.assertIn("no final score", str(caught.exception))


class CrossCheckTests(unittest.TestCase):
    def test_matching_finals_are_kept_and_counted_as_agreed(self):
        a = frame([(1, 1, "Georgia", "Clemson", 30, 10, True)])
        b = frame([(9, 1, "Georgia", "Clemson", 30, 10, True)])
        out, audit = schedule_data.cross_check(a, b)
        self.assertEqual(audit["agreed"], 1)
        self.assertEqual(audit["disagreed"], 0)
        self.assertTrue(bool(out.completed.iloc[0]))

    def test_a_disputed_final_is_unplayed_rather_than_published(self):
        a = frame([(1, 1, "Georgia", "Clemson", 30, 10, True)])
        b = frame([(9, 1, "Georgia", "Clemson", 31, 10, True)])
        out, audit = schedule_data.cross_check(a, b)
        self.assertEqual(audit["disagreed"], 1)
        self.assertFalse(bool(out.completed.iloc[0]))
        self.assertTrue(pd.isna(out.home_points.iloc[0]))
        self.assertEqual(audit["conflicts"][0]["home"], "Georgia")

    def test_differently_named_schools_are_reported_unverified_not_dropped(self):
        a = frame([(1, 1, "Vanderbilt", "Austin Peay", 45, 3, True)])
        b = frame([(9, 1, "Vanderbilt", "Austin Peay St", 45, 3, True)])
        out, audit = schedule_data.cross_check(a, b)
        self.assertEqual(audit["unverified"], 1)
        self.assertEqual(audit["agreed"], 0)
        self.assertTrue(bool(out.completed.iloc[0]))   # kept, just not audited
        self.assertEqual(len(out), 1)                  # and never duplicated


class ConsensusTests(unittest.TestCase):
    def test_cfbd_is_the_spine_and_costs_exactly_one_request(self):
        """The key is capped monthly, so a build must not spend more than one."""
        calls = []

        def safe(endpoint, **kw):
            calls.append(endpoint)
            return [cfbd_game(1, 1, "Georgia", "Clemson", 30, 10)]

        with patch.object(schedule_data.BD, "safe", side_effect=safe), \
                patch.object(schedule_data, "espn_week_rows", return_value=[]), \
                patch.dict("os.environ", {"CFBD_API_KEY": "x"}):
            out, info = schedule_data.fetch_consensus(2026, "auto")
        self.assertEqual(calls, ["games"])
        self.assertEqual(info["provider"], "cfbd")
        self.assertEqual(len(out), 1)

    def test_a_cfbd_failure_falls_through_to_espn_instead_of_killing_the_build(self):
        def boom(*a, **k):
            raise RuntimeError("CFBD 500")

        espn = [dict(id="9", week=1, start_date="2026-09-05", home_team="Georgia",
                     away_team="Clemson", home_conference="SEC", away_conference="SEC",
                     home_points=30, away_points=10, completed=True,
                     neutral=False, conference_game=True)]
        with patch.object(schedule_data.BD, "safe", side_effect=boom), \
                patch.object(schedule_data, "espn_week_rows", return_value=espn), \
                patch.dict("os.environ", {"CFBD_API_KEY": "x"}):
            out, info = schedule_data.fetch_consensus(2026, "auto")
        self.assertEqual(info["provider"], "espn")
        self.assertFalse(info["sources"]["cfbd"]["ok"])
        self.assertTrue(info["sources"]["espn"]["ok"])
        self.assertEqual(len(out), 1)

    def test_both_sources_failing_is_not_survivable(self):
        def boom(*a, **k):
            raise RuntimeError("down")
        with patch.object(schedule_data.BD, "safe", side_effect=boom), \
                patch.object(schedule_data, "espn_week_rows", side_effect=boom), \
                patch.dict("os.environ", {"CFBD_API_KEY": "x"}):
            with self.assertRaises(ValueError):
                schedule_data.fetch_consensus(2026, "auto")

    def test_without_a_key_espn_is_used_and_cfbd_is_never_called(self):
        def safe(*a, **k):
            raise AssertionError("must not spend a CFBD request without a key")
        espn = [dict(id="9", week=1, start_date="2026-09-05", home_team="Georgia",
                     away_team="Clemson", home_conference="SEC", away_conference="SEC",
                     home_points=30, away_points=10, completed=True,
                     neutral=False, conference_game=True)]
        with patch.object(schedule_data.BD, "safe", side_effect=safe), \
                patch.object(schedule_data, "espn_week_rows", return_value=espn), \
                patch.dict("os.environ", {}, clear=True), \
                patch.object(schedule_data.pathlib.Path, "home",
                             return_value=pathlib.Path("/nonexistent")):
            out, info = schedule_data.fetch_consensus(2026, "auto")
        self.assertEqual(info["provider"], "espn")


# Texas's published 2026 regular season (CFBD ids from the last good snapshot,
# which match the official 12-game slate). Home team is listed first.
_TEXAS_REGULAR_2026 = (
    (401856667, 1, "2026-09-05T19:30:00.000Z", "Texas", "Texas State"),
    (401856682, 2, "2026-09-12T23:30:00.000Z", "Texas", "Ohio State"),
    (401856693, 3, "2026-09-20T00:00:00.000Z", "Texas", "UTSA"),
    (401856704, 4, "2026-09-26T16:00:00.000Z", "Tennessee", "Texas"),
    (401856717, 6, "2026-10-10T19:30:00.000Z", "Oklahoma", "Texas"),
    (401856724, 7, "2026-10-17T16:00:00.000Z", "Texas", "Florida"),
    (401856732, 8, "2026-10-24T23:30:00.000Z", "Texas", "Ole Miss"),
    (401856737, 9, "2026-10-31T23:30:00.000Z", "Texas", "Mississippi State"),
    (401856743, 10, "2026-11-07T17:00:00.000Z", "Missouri", "Texas"),
    (401856885, 11, "2026-11-15T00:30:00.000Z", "LSU", "Texas"),
    (401856755, 12, "2026-11-21T20:30:00.000Z", "Texas", "Arkansas"),
    (401856756, 13, "2026-11-28T00:30:00.000Z", "Texas A&M", "Texas"),
)
# Dec. 5 SEC Championship. The regular-season feed includes it; the 12-game
# slate does not. Unplayed, so the ESPN final-score audit cannot remove it.
_SEC_CHAMPIONSHIP_2026 = (
    401869545, 14, "2026-12-05T21:00:00.000Z", "Georgia", "Texas")


def _feed_game(game_id, week, start, home, away, completed=True):
    return dict(id=game_id, week=week, start_date=start, home_team=home,
                away_team=away, completed=completed,
                home_points=24 if completed else None,
                away_points=10 if completed else None,
                home_conference="SEC", away_conference="SEC",
                neutral_site=False, conference_game=True)


def _texas_feed(*extras, drop=()):
    games = [_feed_game(*row) for row in _TEXAS_REGULAR_2026 if row[0] not in drop]
    games.extend(_feed_game(*row) for row in extras)
    return games


def _count_frame(games):
    return pd.DataFrame([
        dict(id=str(g["id"]), week=g["week"], start_date=g["start_date"],
             home_team=g["home_team"], away_team=g["away_team"],
             home_conference="SEC", away_conference="SEC",
             home_points=g["home_points"], away_points=g["away_points"],
             completed=g["completed"], neutral=False, conference_game=True)
        for g in games])


class RegularSeasonCountTests(unittest.TestCase):
    def _fetch(self, games):
        with patch.object(schedule_data.BD, "safe", return_value=games):
            return schedule_data.fetch_schedule(2026, "cfbd")

    def test_verified_sec_championship_row_is_removed_and_the_guard_passes(self):
        games = _texas_feed(_SEC_CHAMPIONSHIP_2026)
        games[-1]["completed"] = False
        games[-1]["home_points"] = None
        games[-1]["away_points"] = None
        # The 12-game guard itself is unchanged. It still rejects this row
        # when the row is left in the schedule.
        with self.assertRaisesRegex(ValueError, "Texas has 13 games, expected 12"):
            schedule_data.validate_schedule(_count_frame(games), {"Texas"})

        out, _ = self._fetch(games)
        self.assertEqual(set(out.id), {str(row[0]) for row in _TEXAS_REGULAR_2026})
        self.assertNotIn("401869545", set(out.id))
        schedule_data.validate_schedule(out, {"Texas"})
        # Same id, different opponent or date, is not this row.
        self.assertFalse(schedule_data._is_verified_extra_regular_game(
            {"id": 401869545, "home_team": "Texas", "away_team": "Texas State",
             "start_date": "2026-09-05T19:30:00.000Z"}))
        self.assertTrue(schedule_data._is_verified_extra_regular_game(
            {"id": "401869545", "home_team": "Georgia", "away_team": "Texas",
             "start_date": "2026-12-05T21:00Z"}))

    def test_a_missing_regular_season_game_still_fails(self):
        out, _ = self._fetch(_texas_feed(drop=(401856756,)))
        with self.assertRaisesRegex(ValueError, "Texas has 11 games, expected 12"):
            schedule_data.validate_schedule(out, {"Texas"})

    def test_an_unknown_extra_row_still_fails(self):
        # A postponed duplicate is not the verified championship row.
        duplicate = (401999001, 1, "2026-09-06T19:30:00.000Z", "Texas", "Texas State")
        out, _ = self._fetch(_texas_feed(duplicate))
        self.assertIn("401999001", set(out.id))
        with self.assertRaisesRegex(ValueError, "Texas has 13 games, expected 12"):
            schedule_data.validate_schedule(out, {"Texas"})


if __name__ == "__main__":
    unittest.main()
