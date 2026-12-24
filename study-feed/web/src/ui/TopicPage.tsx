import { useState } from "react";
import { newId, type Doing, type Goal, type GoalPage, type Step, type TopicGoal } from "../api";
import type { Change } from "../useGoal";
import { count, date, today } from "../words";
import { Dates } from "./Dates";
import { Files } from "./Files";
import { Notes } from "./Notes";
import { Line } from "./parts";

const PATTERNS: Record<string, string> = {
  explain: "Explain … to … in … minutes.",
  calculate: "Calculate … from … without help.",
  compare: "Compare … and … and say when each fits.",
  decide: "Decide between … and … and give reasons.",
  make: "Make … that …",
  perform: "Perform … in front of …",
};
const DOING: Doing[] = ["read", "explain", "calculate", "compare", "write", "make", "review"];

type Props = { page: GoalPage; goal: TopicGoal; change: Change<TopicGoal> };

/** The page of a topic: a frame that you fill. */
export function TopicPage({ page, goal, change }: Props) {
  return (
    <>
      {page.files.length === 0 && (
        <p className="ask">
          The app gives you a frame for this topic, but no lessons. Those come from your own files, notes and links.
        </p>
      )}
      <Target goal={goal} change={change} />
      <Tries goal={goal} change={change} />
      <Files page={page} change={change as Change<Goal>} />
      <section aria-labelledby="notes">
        <h2 id="notes">Notes</h2>
        <Notes stored={goal.notes} save={(notes) => change({ notes })} />
      </section>
      <Links goal={goal} change={change} />
      <Steps goal={goal} change={change} />
      <Dates page={page} save={(day) => change({ day: day as TopicGoal["day"] })} />
    </>
  );
}

type Part = Omit<Props, "page">;

function Target({ goal, change }: Part) {
  const [draft, setDraft] = useState<string>();
  return (
    <section aria-labelledby="target">
      <h2 id="target">Final task</h2>
      {draft === undefined ? (
        <p>
          {goal.target}{" "}
          <button className="small" onClick={() => setDraft(goal.target)}>
            Change
          </button>
        </p>
      ) : (
        <>
          <div className="pick" role="group" aria-label="Patterns to fill in">
            {Object.entries(PATTERNS).map(([name, pattern]) => (
              <button key={name} className="small" onClick={() => setDraft(pattern)}>
                {name}
              </button>
            ))}
          </div>
          <Line
            key={draft}
            label="Final task"
            button="Save"
            value={draft}
            save={async (target) => {
              const saved = await change({ target });
              if (saved) setDraft(undefined);
              return saved;
            }}
          />
          <button className="small" onClick={() => setDraft(undefined)}>
            Leave it as it was
          </button>
        </>
      )}
      <h3>Signs of success</h3>
      {goal.signs.length === 0 && <p className="quiet">How will you see that you can do it? Name two or three.</p>}
      <ul className="rows">
        {goal.signs.map((sign, i) => (
          <li key={`${i} ${sign}`}>
            {sign}
            <button
              className="small"
              aria-label={`Remove the sign ${sign}`}
              onClick={() => change(({ signs }) => ({ signs: signs.filter((other) => other !== sign) }))}
            >
              ✕
            </button>
          </li>
        ))}
      </ul>
      <Line
        label="A sign of success"
        placeholder="For example: it takes three minutes"
        button="Add"
        save={(sign) => change(({ signs }) => ({ signs: signs.includes(sign) ? signs : [...signs, sign] }))}
      />
    </section>
  );
}

function Tries({ goal, change }: Part) {
  const [trying, setTrying] = useState(false);
  const [met, setMet] = useState<string[]>([]);
  const [remark, setRemark] = useState("");
  return (
    <section aria-labelledby="tries">
      <h2 id="tries">Try the final task</h2>
      <ul className="rows">
        {goal.tries.map((one) => (
          <li key={one.id}>
            <span>
              {date(one.day)}
              {one.met.length > 0 && ` · seen: ${one.met.join(", ")}`}
              {one.remark && ` · ${one.remark}`}
            </span>
            <button
              className="small"
              aria-label={`Remove the try of ${date(one.day)}`}
              onClick={() => change(({ tries }) => ({ tries: tries.filter((other) => other.id !== one.id) }))}
            >
              ✕
            </button>
          </li>
        ))}
      </ul>
      {trying ? (
        <form
          className="facts"
          onSubmit={async (e) => {
            e.preventDefault();
            const done = { id: newId("t"), day: today(), met: goal.signs.filter((s) => met.includes(s)), remark };
            if (await change(({ tries }) => ({ tries: [...tries, done] }))) {
              setTrying(false);
              setMet([]);
              setRemark("");
            }
          }}
        >
          <p>
            Do it now: <strong>{goal.target}</strong>
          </p>
          {goal.signs.length > 0 && (
            <fieldset>
              <legend>Which signs did you see?</legend>
              {goal.signs.map((sign) => (
                <label key={sign} className="tick">
                  <input
                    type="checkbox"
                    checked={met.includes(sign)}
                    onChange={(e) => setMet(e.target.checked ? [...met, sign] : met.filter((other) => other !== sign))}
                  />
                  {sign}
                </label>
              ))}
            </fieldset>
          )}
          <label>
            What was missing?
            <input value={remark} onChange={(e) => setRemark(e.target.value)} />
          </label>
          <div className="pick">
            <button className="main">Save this try</button>
            <button type="button" onClick={() => setTrying(false)}>
              Cancel
            </button>
          </div>
        </form>
      ) : (
        <>
          <p className="quiet">
            {goal.tries.length === 0
              ? "Try it once without preparing. It shows what is missing. You may skip this."
              : "Do it again when you have worked through your steps. You decide whether it counts."}
          </p>
          <button onClick={() => setTrying(true)}>{goal.tries.length === 0 ? "Try it now" : "Try it again"}</button>
        </>
      )}
    </section>
  );
}

function Links({ goal, change }: Part) {
  const [name, setName] = useState("");
  const [address, setAddress] = useState("");
  return (
    <section aria-labelledby="links">
      <h2 id="links">Links</h2>
      <ul className="rows">
        {goal.links.map((link) => (
          <li key={link.id}>
            <a href={link.address} target="_blank" rel="noreferrer">
              {link.name} ↗
            </a>
            <button
              className="small"
              aria-label={`Remove the link ${link.name}`}
              onClick={() => change(({ links }) => ({ links: links.filter((other) => other.id !== link.id) }))}
            >
              ✕
            </button>
          </li>
        ))}
      </ul>
      <form
        className="line"
        onSubmit={async (e) => {
          e.preventDefault();
          const link = { id: newId("l"), name: name.trim() || address.trim(), address: address.trim() };
          if (await change(({ links }) => ({ links: [...links, link] }))) {
            setName("");
            setAddress("");
          }
        }}
      >
        <input aria-label="Name of the link" placeholder="Name" value={name} onChange={(e) => setName(e.target.value)} />
        <input
          aria-label="Address of the link"
          placeholder="https://"
          value={address}
          onChange={(e) => setAddress(e.target.value)}
        />
        <button disabled={!address.trim()}>Add</button>
      </form>
    </section>
  );
}

function Steps({ goal, change }: Part) {
  const [editing, setEditing] = useState<string>(); // the ID of a step, or "new"
  const { steps } = goal;
  const left = steps.filter((step) => !step.done_on);

  const replaceStep = (id: string, changes: Partial<Step>) =>
    change(({ steps }) => ({ steps: steps.map((step) => (step.id === id ? { ...step, ...changes } : step)) }));
  const move = (id: string, by: 1 | -1) =>
    change(({ steps }) => {
      const order = [...steps];
      const at = order.findIndex((step) => step.id === id);
      const to = at + by;
      if (at >= 0 && order[to]) [order[at], order[to]] = [order[to], order[at]];
      return { steps: order };
    });

  return (
    <section aria-labelledby="steps">
      <h2 id="steps">Steps</h2>
      {steps.length === 0 && <p className="quiet">Each step has something to do, and a way to check it.</p>}
      <ol className="rows">
        {steps.map((step, i) =>
          editing === step.id ? (
            <li key={step.id}>
              <StepForm
                step={step}
                cancel={() => setEditing(undefined)}
                save={async (changes) => {
                  const saved = await replaceStep(step.id, changes);
                  if (saved) setEditing(undefined);
                  return saved;
                }}
              />
            </li>
          ) : (
            <li key={step.id}>
              <label className="tick">
                <input
                  type="checkbox"
                  checked={step.done_on !== null}
                  onChange={(e) => replaceStep(step.id, { done_on: e.target.checked ? today() : null })}
                />
                <span>
                  {step.task}
                  <span className="quiet">
                    <br />
                    {step.do} · {count(step.minutes, "minute")} · {step.effort} · done when: {step.done_when}
                    {step.done_on && ` · done on ${date(step.done_on)}`}
                  </span>
                </span>
              </label>
              <span className="tools">
                <button className="small" aria-label={`Move up: ${step.task}`} disabled={i === 0} onClick={() => move(step.id, -1)}>
                  ↑
                </button>
                <button
                  className="small"
                  aria-label={`Move down: ${step.task}`}
                  disabled={i === steps.length - 1}
                  onClick={() => move(step.id, 1)}
                >
                  ↓
                </button>
                <button className="small" aria-label={`Change: ${step.task}`} onClick={() => setEditing(step.id)}>
                  Change
                </button>
                <button
                  className="small"
                  aria-label={`Remove: ${step.task}`}
                  onClick={() => change(({ steps }) => ({ steps: steps.filter((other) => other.id !== step.id) }))}
                >
                  ✕
                </button>
              </span>
            </li>
          ),
        )}
      </ol>
      {steps.length > 0 && (
        <p className="quiet">
          {left.length > 0
            ? `${count(left.reduce((sum, step) => sum + step.minutes, 0), "minute")} left`
            : "All steps are done. Now do the final task again."}
        </p>
      )}
      {editing === "new" ? (
        <StepForm
          cancel={() => setEditing(undefined)}
          save={async (fields) => {
            const step: Step = { ...fields, id: newId("s"), done_on: null };
            const saved = await change(({ steps }) => ({ steps: [...steps, step] }));
            if (saved) setEditing(undefined);
            return saved;
          }}
        />
      ) : (
        <button onClick={() => setEditing("new")}>Add a step</button>
      )}
    </section>
  );
}

function StepForm(props: {
  step?: Step;
  save: (fields: Omit<Step, "id" | "done_on">) => Promise<boolean>;
  cancel: () => void;
}) {
  const [task, setTask] = useState(props.step?.task ?? "");
  const [doneWhen, setDoneWhen] = useState(props.step?.done_when ?? "");
  const [doing, setDoing] = useState<Doing>(props.step?.do ?? "read");
  const [minutes, setMinutes] = useState(String(props.step?.minutes ?? 20));
  const [effort, setEffort] = useState<Step["effort"]>(props.step?.effort ?? "light");
  return (
    <form
      className="facts"
      onSubmit={(e) => {
        e.preventDefault();
        props.save({ do: doing, task, done_when: doneWhen, minutes: Number(minutes), effort });
      }}
    >
      <label>
        What do you do?
        <input autoFocus required value={task} onChange={(e) => setTask(e.target.value)} />
      </label>
      <label>
        It's done when
        <input required value={doneWhen} onChange={(e) => setDoneWhen(e.target.value)} />
      </label>
      <div className="columns">
        <label>
          Kind
          <select value={doing} onChange={(e) => setDoing(e.target.value as Doing)}>
            {DOING.map((kind) => (
              <option key={kind}>{kind}</option>
            ))}
          </select>
        </label>
        <label>
          Minutes
          <input type="number" min={1} step={1} required value={minutes} onChange={(e) => setMinutes(e.target.value)} />
        </label>
        <label>
          Effort
          <select value={effort} onChange={(e) => setEffort(e.target.value as Step["effort"])}>
            <option>light</option>
            <option>hard</option>
          </select>
        </label>
      </div>
      <div className="pick">
        <button className="main">Save step</button>
        <button type="button" onClick={props.cancel}>
          Cancel
        </button>
      </div>
    </form>
  );
}
