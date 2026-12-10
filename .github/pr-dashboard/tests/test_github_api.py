import unittest

from pr_dashboard import github_api

BOARD_ID = "board"


def make_pr_data(
    *,
    author_data: dict | None,
    review_author_data: dict,
    item_project_ids: tuple[str, ...],
) -> dict:
    return {
        "number": 1,
        "isDraft": False,
        "reviewDecision": "REVIEW_REQUIRED",
        "author": author_data,
        "assignees": {"nodes": []},
        "reviews": {
            "pageInfo": {"hasPreviousPage": False, "startCursor": None},
            "nodes": [{"author": review_author_data, "state": "COMMENTED", "submittedAt": "2026-11-01T12:00:00Z"}],
        },
        "timelineItems": {"nodes": []},
        "comments": {"nodes": []},
        "projectItems": {
            "nodes": [
                {"id": f"item-in-{_project_id}", "project": {"id": _project_id}, "status": None, "review_by": None}
                for _project_id in item_project_ids
            ],
        },
    }


class TestGithubApi_PullRequestActivity(unittest.TestCase):

    def test_pr_with_deleted_author_is_read(
        self,
    ):
        pr_data = make_pr_data(
            author_data=None,
            review_author_data={"__typename": "User", "login": "reviewer"},
            item_project_ids=(BOARD_ID, ),
        )
        activity = github_api._get_pull_request_activity(
            repo="owner/name",
            pr_data=pr_data,
            project_id=BOARD_ID,
        )
        self.assertEqual(len(activity.feedback_times), 1)

    def test_board_item_is_matched_by_project_id(
        self,
    ):
        pr_data = make_pr_data(
            author_data={"login": "author"},
            review_author_data={"__typename": "User", "login": "author"},
            item_project_ids=("other-owners-board", BOARD_ID),
        )
        activity = github_api._get_pull_request_activity(
            repo="owner/name",
            pr_data=pr_data,
            project_id=BOARD_ID,
        )
        self.assertEqual(activity.board_item.item_id, f"item-in-{BOARD_ID}")
        self.assertEqual(len(activity.feedback_times), 0)


if __name__ == "__main__":
    unittest.main()
