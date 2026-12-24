import type { ExamGoal, GoalPage, Topic } from "../api";
import type { Change, EditionQuestion } from "../useGoal";
import { Pick } from "./parts";

const weight = (topic: Topic | null) => (topic ? `${topic.name}, ${topic.weight.join("–")} %` : "not in it");

/** Edition, level, section and pathway: what an exam still needs to know from you, or what you chose. */
export function ExamChoice(props: {
  page: GoalPage;
  goal: ExamGoal;
  change: Change<ExamGoal>;
  question?: EditionQuestion;
  dropQuestion: () => void;
}) {
  const { page, goal, change, question } = props;
  const { exam, editions } = page;
  const name = (id: string | null) => {
    const edition = editions.find((e) => e.id === id);
    return edition ? `${edition.name}, ${edition.edition}` : "this edition";
  };
  if (editions.length < 2 && !exam?.parts.length && !exam?.pathways.length) return null;
  return (
    <section aria-labelledby="choices">
      <h2 id="choices">Your choice</h2>
      {editions.length > 1 && (
        <Pick
          label={editions.some((e) => e.level) ? "Level and year" : "Edition"}
          options={editions.map((e) => ({ value: e.id, name: e.name, hint: e.edition }))}
          chosen={goal.profile}
          pick={(profile) => change({ profile })}
        />
      )}
      {question && (
        <div className="ask" role="status">
          <p>
            <strong>{name(question.profile)}</strong> changes {question.changes.length} topics. Nothing is changed yet.
          </p>
          <table>
            <thead>
              <tr>
                <th>Now</th>
                <th>Then</th>
              </tr>
            </thead>
            <tbody>
              {question.changes.map(({ before, after }) => (
                <tr key={(before ?? after)!.name}>
                  <td>{weight(before)}</td>
                  <td>{weight(after)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="pick">
            <button onClick={() => change({ profile: question.profile }, { confirmed: true })}>
              Change to {name(question.profile)}
            </button>
            <button onClick={props.dropQuestion}>Keep {name(goal.profile)}</button>
          </div>
        </div>
      )}
      {exam && exam.parts.length > 0 && (
        <>
          <h3>Section</h3>
          <Pick
            label="Section"
            options={exam.parts.map((part) => ({
              value: part.name,
              name: part.name,
              hint: [
                part.group,
                part.multiple_choice && `${part.multiple_choice} choices`,
                part.simulations && `${part.simulations} simulations`,
              ]
                .filter(Boolean)
                .join(" · "),
            }))}
            chosen={goal.part}
            pick={(part) => change({ part })}
          />
        </>
      )}
      {exam && exam.pathways.length > 0 && (
        <>
          <h3>Pathway</h3>
          <Pick
            label="Pathway"
            options={exam.pathways.map((pathway) => ({ value: pathway, name: pathway }))}
            chosen={goal.pathway}
            pick={(pathway) => change({ pathway })}
          />
        </>
      )}
    </section>
  );
}
