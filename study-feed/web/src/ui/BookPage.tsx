import type { Goal, GoalPage } from "../api";
import type { Change } from "../useGoal";
import { size } from "../words";
import { Dates } from "./Dates";

/** The page of a book. Its pages and contents come with step 2, HTML and EPUB with step 7. */
export function BookPage({ page, change }: { page: GoalPage; change: Change<Goal> }) {
  return (
    <>
      <section aria-labelledby="file">
        <h2 id="file">File</h2>
        {page.files.map((file) => (
          <p key={file.id}>
            {file.file}{" "}
            <span className="quiet">
              · {file.file.split(".").pop()!.toUpperCase()} · {size(file.size)}
            </span>
          </p>
        ))}
        <p className="quiet">The app stores a copy on this computer. It can't open files for reading yet.</p>
      </section>
      <Dates page={page} save={(day) => change({ day } as Partial<Goal>)} />
    </>
  );
}
