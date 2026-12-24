import { useEffect, useState } from "react";
import { api, Refused, type ExamChoice, type GoalView } from "../api";
import { GoalList } from "./GoalList";
import { FileButton, Line, Problem, Screen } from "./parts";

const EXAMS: [Exclude<ExamChoice, "own">, string][] = [
  ["soa-p", "SOA P"],
  ["soa-fm", "SOA FM"],
  ["soa-inv-101", "SOA INV 101"],
  ["cpa", "CPA"],
  ["cfa", "CFA"],
];

/** The first screen: your goals, and the three ways to study. */
export function Start() {
  const [goals, setGoals] = useState<GoalView[]>();
  const [problem, setProblem] = useState<string>();
  const [busy, setBusy] = useState(false);
  const [again, setAgain] = useState<{ choice: ExamChoice; name: string; goals: GoalView[] }>();

  useEffect(() => {
    api.goals().then(setGoals, (e: Refused) => setProblem(e.message));
  }, []);

  /** Does something that ends at the page of a goal. */
  async function go(find: () => Promise<string>) {
    if (busy) return false;
    setBusy(true);
    setProblem(undefined);
    try {
      location.hash = `#/goal/${await find()}`;
      return true;
    } catch (e) {
      setProblem((e as Error).message);
      return false;
    } finally {
      setBusy(false);
    }
  }

  const add = (choices: object) => go(async () => (await api.addGoal(choices)).goal.id);

  function choose(choice: ExamChoice, name: string) {
    const same = (goals ?? []).filter((g) => !g.archived && g.goal.kind === "exam" && g.goal.choice === choice);
    if (same.length) setAgain({ choice, name, goals: same });
    else add({ kind: "exam", choice });
  }

  return (
    <Screen title="Study Feed">
      <Problem>{problem}</Problem>
      {goals && <GoalList goals={goals} />}

      <section aria-labelledby="exam">
        <h2 id="exam">Study for an exam</h2>
        <div className="pick">
          {EXAMS.map(([choice, name]) => (
            <button key={choice} disabled={busy || !goals} onClick={() => choose(choice, name)}>
              {name}
            </button>
          ))}
          <a className="button" href="#/other-exam">
            Other exam
          </a>
        </div>
        {again && (
          <div className="ask" role="status">
            <p>You have a goal for {again.name} already.</p>
            <div className="pick">
              {again.goals.map((view) => (
                <a key={view.goal.id} className="button" href={`#/goal/${view.goal.id}`}>
                  Open {view.title}
                </a>
              ))}
              <button disabled={busy} onClick={() => add({ kind: "exam", choice: again.choice })}>
                Add another
              </button>
            </div>
          </div>
        )}
      </section>

      <section aria-labelledby="book">
        <h2 id="book">Study a book</h2>
        <FileButton
          busy={busy}
          take={(file) =>
            go(async () => {
              const added = await api.addFile(file);
              return added.book_goals[0] ?? (await api.addGoal({ kind: "book", materials: [added.file.id] })).goal.id;
            })
          }
        >
          Upload PDF, HTML or EPUB
        </FileButton>
      </section>

      <section aria-labelledby="topic">
        <h2 id="topic">Learn a topic</h2>
        <Line
          label="What do you want to be able to do?"
          placeholder="What do you want to be able to do?"
          button="Start"
          save={(target) => add({ kind: "topic", target })}
        />
      </section>
    </Screen>
  );
}
