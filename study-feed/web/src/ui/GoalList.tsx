import type { GoalView } from "../api";
import { date, daysLeft } from "../words";

function Row({ view }: { view: GoalView }) {
  return (
    <li>
      <a href={`#/goal/${view.goal.id}`}>{view.title}</a>
      <span className="quiet">
        {view.date && `${date(view.date.day)} · ${daysLeft(view.date)}`}
        {view.date && view.open.length > 0 && " · "}
        {view.open.length > 0 && `still open: ${view.open.join(", ")}`}
      </span>
    </li>
  );
}

/** Your goals, the next date first. The server puts them in this order. */
export function GoalList({ goals }: { goals: GoalView[] }) {
  const active = goals.filter((view) => !view.archived);
  const archived = goals.filter((view) => view.archived);
  return (
    <>
      {active.length > 0 && (
        <section aria-labelledby="continue">
          <h2 id="continue">Continue</h2>
          <ul className="goals">
            {active.map((view) => (
              <Row key={view.goal.id} view={view} />
            ))}
          </ul>
        </section>
      )}
      {archived.length > 0 && (
        <details>
          <summary>Archive ({archived.length})</summary>
          <ul className="goals">
            {archived.map((view) => (
              <Row key={view.goal.id} view={view} />
            ))}
          </ul>
        </details>
      )}
    </>
  );
}
