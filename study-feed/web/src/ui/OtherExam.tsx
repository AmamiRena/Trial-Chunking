import { useEffect, useState, type ReactNode } from "react";
import { api, Refused, type Profile, type QuestionKind } from "../api";
import { KINDS } from "./ExamPage";
import { Problem, Screen } from "./parts";

const NUMBERS = ["questions", "choices", "minutes", "points"] as const;
type Row = { key?: string | null; name: string; low: string; high: string };
type Form = Record<"name" | "source" | "day" | "until" | "parts" | (typeof NUMBERS)[number], string> & {
  kinds: QuestionKind[];
  topics: Row[];
};

const text = (value: unknown) => (value == null ? "" : String(value));
const orNull = (value: string) => value.trim() || null;
const number = (value: string) => (value.trim() ? Number(value) : null);

function filled(exam?: Profile): Form {
  const [sitting] = exam?.sittings ?? [];
  return {
    name: text(exam?.name),
    source: text(exam?.source),
    day: text(sitting?.first),
    until: text(sitting?.register_until),
    parts: (exam?.parts ?? []).map((part) => part.name).join(", "),
    questions: text(exam?.questions),
    choices: text(exam?.choices),
    minutes: text(exam?.minutes),
    points: text(exam?.points),
    kinds: exam?.kinds ?? [],
    topics: (exam?.topics ?? []).map(({ key, name, weight }) => ({
      key,
      name,
      low: text(weight[0]),
      high: text(weight[1]),
    })),
  };
}

/** What the form says, on top of facts that it doesn't show. */
function facts(form: Form, seen?: Profile) {
  const names = [...new Set(form.parts.split(",").map((name) => name.trim()).filter(Boolean))];
  return {
    ...seen,
    name: form.name,
    source: orNull(form.source),
    kinds: form.kinds,
    ...Object.fromEntries(NUMBERS.map((name) => [name, number(form[name])])),
    parts: names.map((name) => seen?.parts.find((part) => part.name === name) ?? { name }),
    topics: form.topics.map(({ key, name, low, high }) => ({
      key,
      name,
      weight: [number(low) ?? number(high), number(high) ?? number(low)], // one number is enough
    })),
    sittings: form.day ? [{ first: form.day, last: form.day, register_until: orNull(form.until) }] : [],
  };
}

/** The form for an exam that isn't prepared. Its name is enough. With `goal` it changes the facts of that one. */
export function OtherExam({ goal }: { goal?: string }) {
  const [seen, setSeen] = useState<Profile>();
  const [form, setForm] = useState<Form>();
  const [problem, setProblem] = useState<Refused>();
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!goal) {
      setForm(filled());
      return;
    }
    api.goal(goal).then(
      ({ exam }) => {
        if (exam?.choice !== "own") return setProblem(new Refused("The facts of this exam can't be changed here."));
        setSeen(exam);
        setForm(filled(exam));
      },
      (e: Refused) => setProblem(e),
    );
  }, [goal]);

  const title = goal ? "Facts about your exam" : "Other exam";
  if (!form) return <Screen title={title}>{<Problem>{problem?.message}</Problem>}</Screen>;

  const set = (changes: Partial<Form>) => setForm({ ...form, ...changes });
  const setRow = (at: number, changes: Partial<Row>) =>
    set({ topics: form.topics.map((row, i) => (i === at ? { ...row, ...changes } : row)) });

  async function save() {
    if (busy) return;
    // rows that were left empty don't count
    const now = { ...form!, topics: form!.topics.filter((row) => row.name.trim() || row.low || row.high) };
    setForm(now);
    if (now.until && !now.day) {
      setProblem(new Refused("", { "sittings.0.first": "is needed for the last day to register" }));
      return;
    }
    setBusy(true);
    setProblem(undefined);
    try {
      let id = goal;
      if (seen) await api.changeExam(seen, facts(now, seen));
      else {
        const exam = await api.addExam(facts(now));
        const day = now.day ? { from: "calendar", first: now.day } : null;
        id = (await api.addGoal({ kind: "exam", choice: "own", profile: exam.id, day })).goal.id;
      }
      location.hash = `#/goal/${id}`;
    } catch (e) {
      const refused = e as Refused;
      if (refused.now) {
        setSeen(refused.now as Profile);
        setProblem(new Refused(`${refused.message} Save again to replace what is stored now, or reload to see it.`));
      } else setProblem(refused);
    } finally {
      setBusy(false);
    }
  }

  // each problem stands beside its field. The ones left over come first
  const shown = new Set<string>();
  const wrong = (field: string): ReactNode => {
    const found = Object.entries(problem?.problems ?? {}).filter(([at]) => at === field || at.startsWith(`${field}.`));
    found.forEach(([at]) => shown.add(at));
    return found.length > 0 && <span className="wrong">{found[0][1]}</span>;
  };
  const input = (name: Exclude<keyof Form, "kinds" | "topics">, label: string, field: string, more = {}) => (
    <label>
      {label}
      <input value={form[name]} onChange={(e) => set({ [name]: e.target.value })} {...more} />
      {wrong(field)}
    </label>
  );

  const fields = (
    <>
      {input("name", "Name of the exam", "name", { required: true, autoFocus: !goal })}
      <p className="quiet">The name is enough. Everything else can wait.</p>
      <div className="columns">
        {input("day", "Date", "sittings.0.first", { type: "date" })}
        {input("until", "Last day to register", "sittings.0.register_until", { type: "date" })}
      </div>
      {input("source", "Official link", "source", { placeholder: "https://" })}
      {input("parts", "Sections, with commas between them", "parts")}

      <fieldset>
        <legend>Topics, with their share of the exam in percent</legend>
        {form.topics.map((row, i) => (
          <div key={i} className="topic">
            <input
              aria-label={`Topic ${i + 1}`}
              placeholder="Topic"
              value={row.name}
              onChange={(e) => setRow(i, { name: e.target.value })}
            />
            <input
              aria-label={`Lowest share of topic ${i + 1}`}
              placeholder="from"
              inputMode="numeric"
              value={row.low}
              onChange={(e) => setRow(i, { low: e.target.value })}
            />
            <input
              aria-label={`Highest share of topic ${i + 1}`}
              placeholder="to"
              inputMode="numeric"
              value={row.high}
              onChange={(e) => setRow(i, { high: e.target.value })}
            />
            <button
              type="button"
              className="small"
              aria-label={`Remove topic ${i + 1}`}
              onClick={() => set({ topics: form.topics.filter((_, at) => at !== i) })}
            >
              ✕
            </button>
            {wrong(`topics.${i}`)}
          </div>
        ))}
        <button type="button" onClick={() => set({ topics: [...form.topics, { name: "", low: "", high: "" }] })}>
          Add a topic
        </button>
      </fieldset>

      <fieldset>
        <legend>Kinds of questions</legend>
        {(Object.keys(KINDS) as QuestionKind[]).map((kind) => (
          <label key={kind} className="tick">
            <input
              type="checkbox"
              checked={form.kinds.includes(kind)}
              onChange={(e) =>
                set({ kinds: e.target.checked ? [...form.kinds, kind] : form.kinds.filter((k) => k !== kind) })
              }
            />
            {KINDS[kind]}
          </label>
        ))}
      </fieldset>
      <div className="columns">
        {input("questions", "Number of questions", "questions", { inputMode: "numeric" })}
        {input("choices", "Choices for each (3, 4 or 5)", "choices", { inputMode: "numeric" })}
        {input("minutes", "Minutes", "minutes", { inputMode: "numeric" })}
        {input("points", "Points", "points", { inputMode: "numeric" })}
      </div>
    </>
  );
  const elsewhere = Object.entries(problem?.problems ?? {}).filter(([at]) => !shown.has(at));

  return (
    <Screen title={title}>
      <form
        className="facts"
        noValidate
        onSubmit={(e) => {
          e.preventDefault();
          save();
        }}
      >
        {fields}
        <Problem>
          {problem &&
            (shown.size > 0 && elsewhere.length === 0 ? "Not saved. Please look at the marked fields." : problem.message)}
        </Problem>
        <div className="pick">
          <button className="main" disabled={busy}>
            {goal ? "Save" : "Add this exam"}
          </button>
          <a className="button" href={goal ? `#/goal/${goal}` : "#/"}>
            Cancel
          </a>
        </div>
      </form>
    </Screen>
  );
}
