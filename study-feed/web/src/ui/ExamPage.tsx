import type { ExamGoal, Goal, GoalPage, Profile, QuestionKind, Reading } from "../api";
import type { Change, EditionQuestion } from "../useGoal";
import { count, date, time } from "../words";
import { Dates } from "./Dates";
import { ExamChoice } from "./ExamChoice";
import { Files } from "./Files";
import { Out } from "./parts";

export const KINDS: Record<QuestionKind, string> = {
  choices: "multiple choice",
  written: "written answers",
  excel: "Excel",
  case: "cases",
  simulation: "simulations",
};

/** The page of an exam. */
export function ExamPage(props: {
  page: GoalPage;
  goal: ExamGoal;
  change: Change<ExamGoal>;
  question?: EditionQuestion;
  dropQuestion: () => void;
}) {
  const { page, goal, change } = props;
  const { exam, example } = page;
  return (
    <>
      <ExamChoice {...props} />
      {exam && exam.sittings.length > 0 && page.open.includes("section") && (
        <p className="ask">The official dates depend on the section. Choose it first.</p>
      )}
      <Dates
        page={page}
        // a tick for one sitting says nothing about another
        save={(day) => change(day?.from === "own" ? { day } : { day, registered: false })}
        registered={goal.registered}
        setRegistered={(registered) => change({ registered })}
      />
      {exam && <Topics exam={exam} missing={page.topic_missing} goal={goal} />}
      {!exam && example && <Topics exam={example} example />}
      {exam && <Facts exam={exam} goal={goal} />}
      {exam?.scope && <Readings exam={exam} />}
      <Files page={page} change={change as Change<Goal>} />
    </>
  );
}

function Topics(props: { exam: Profile; example?: boolean; missing?: boolean; goal?: ExamGoal }) {
  const { exam, example } = props;
  if (!exam.topics.length && exam.choice === "own") return null;
  return (
    <section aria-labelledby="topics">
      <h2 id="topics">Topics and weights</h2>
      {example && (
        <p className="ask">
          Only an example, from {exam.name} {exam.edition}. Choose your level and year to see your own.
        </p>
      )}
      {exam.topics.length ? (
        <table>
          <tbody>
            {exam.topics.map((topic) => (
              <tr key={topic.name}>
                <th scope="row">{topic.name}</th>
                <td className="number">{topic.weight.join("–")} %</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        <p>They aren't in the app yet. The official page lists them.</p>
      )}
      {props.missing && props.goal && (
        <p className="ask">
          The weights don't add up to about 100 %. Is a topic missing?{" "}
          <a href={`#/goal/${props.goal.id}/facts`}>Look at the topics</a>
        </p>
      )}
    </section>
  );
}

function Facts({ exam, goal }: { exam: Profile; goal: ExamGoal }) {
  const own = exam.choice === "own";
  const facts = [
    ["Questions", exam.questions && String(exam.questions)],
    ["Cases", exam.cases && String(exam.cases)],
    ["Written sets", exam.written_sets && String(exam.written_sets)],
    ["Kinds", exam.kinds.map((kind) => KINDS[kind]).join(", ")],
    ["Choices for each question", exam.choices && String(exam.choices)],
    ["Time", exam.minutes && time(exam.minutes)],
    ["Points", exam.points && String(exam.points)],
    ["Edition", exam.edition],
  ].filter(([, fact]) => fact);
  return (
    <section aria-labelledby="facts">
      <h2 id="facts">Facts</h2>
      {facts.length > 0 && (
        <dl>
          {facts.map(([name, fact]) => (
            <div key={name}>
              <dt>{name}</dt>
              <dd>{fact}</dd>
            </div>
          ))}
        </dl>
      )}
      <p className="links">
        {exam.source && <Out to={exam.source}>Official page</Out>}
        {exam.calendar && <Out to={exam.calendar}>Official dates</Out>}
        {exam.question_files && <Out to={exam.question_files.questions}>Sample questions</Out>}
        {exam.question_files && <Out to={exam.question_files.solutions}>Their solutions</Out>}
      </p>
      {exam.checked_on && <p className="quiet">Checked on {date(exam.checked_on)}. Organizations may change them.</p>}
      {exam.to_confirm && exam.to_confirm.length > 0 && (
        <p className="quiet">Still to confirm: {exam.to_confirm.join(", ")}.</p>
      )}
      {own && <a href={`#/goal/${goal.id}/facts`}>Add or change facts</a>}
    </section>
  );
}

function place(reading: Reading, books: Record<string, string>): string {
  if (reading.note) return `${reading.title} (${reading.note})`;
  const book = books[reading.book!];
  const chapter = `${book}, chapter ${reading.chapter}`;
  const sections = reading.sections!;
  if (sections === "all") return chapter;
  if (!/^\d/.test(sections)) return `${chapter}, ${sections}`; // such as "Introduction"
  return `${chapter}, ${/[-,]/.test(sections) ? "sections" : "section"} ${sections}`;
}

/** The reading list, under the outcomes for which each reading is assigned. */
function Readings({ exam }: { exam: Profile }) {
  const { readings, books, note } = exam.scope!;
  const groups = new Map<string, Reading[]>();
  for (const reading of readings) {
    const outcomes = reading.outcomes.join(", ");
    groups.set(outcomes, [...(groups.get(outcomes) ?? []), reading]);
  }
  const background = readings.filter((reading) => reading.background).length;
  return (
    <section aria-labelledby="readings">
      <h2 id="readings">Reading list</h2>
      <p>
        {readings.length - background} required and {count(background, "background reading")}
      </p>
      {exam.topics.map((topic, i) => (
        <details key={topic.name}>
          <summary>{topic.name}</summary>
          {[...groups]
            .filter(([outcomes]) => parseInt(outcomes) === i + 1)
            .map(([outcomes, assigned]) => (
              <div key={outcomes}>
                <h3>
                  {outcomes.includes(",") ? "Outcomes" : "Outcome"} {outcomes}
                </h3>
                <ul>
                  {assigned.map((reading) => (
                    <li key={place(reading, books)}>
                      {place(reading, books)}
                      {reading.except.length > 0 && `, without ${reading.except.join(", ")}`}
                      {reading.until && `, until “${reading.until}”`}
                      {reading.background && <span className="tag">background</span>}
                    </li>
                  ))}
                </ul>
              </div>
            ))}
        </details>
      ))}
      {note && <p className="quiet">{note}</p>}
    </section>
  );
}
