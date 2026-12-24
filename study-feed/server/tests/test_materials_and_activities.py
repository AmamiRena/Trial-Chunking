import pytest

from app.domain.activities import Activity
from app.domain.materials import Material
from app.domain.records import Refused, read


@pytest.mark.parametrize("file", ["Book.PDF", "page.html", "page.htm", "novel.epub", "Zinsen & Kurse 2.pdf"])
def test_accepted_files(file):
    assert read(Material, {"id": "doc-1", "file": file, "holds": "reading"}).file == file


@pytest.mark.parametrize("file", ["notes.docx", "notes.md", "archive.epub.exe", "pdf", ""])
def test_other_files_are_refused(file):
    with pytest.raises(Refused, match="^file: "):
        read(Material, {"id": "doc-1", "file": file, "holds": "reading"})


ACTIVITY = {
    "id": "a-1",
    "do": "calculate",
    "task": "Turn a Macaulay duration into a modified duration.",
    "done_when": "Your result agrees with the printed solution.",
    "minutes": 10,
    "effort": "hard",
}


@pytest.mark.parametrize("do", ["read", "explain", "calculate", "compare", "write", "make", "review"])
def test_what_you_can_do(do):
    assert read(Activity, ACTIVITY | {"do": do}).do == do


@pytest.mark.parametrize(
    "changed", [{"do": "watch"}, {"done_when": ""}, {"minutes": 0}, {"effort": "medium"}, {"task": None}]
)
def test_an_activity_has_a_time_and_an_end(changed):
    (field,) = changed
    with pytest.raises(Refused, match=f"^{field}: "):
        read(Activity, ACTIVITY | changed)
