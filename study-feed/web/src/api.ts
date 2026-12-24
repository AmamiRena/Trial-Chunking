/** What the server under `/v1` takes and gives. The records are described in server/app/domain and goals/views.py. */

export type ExamChoice = "soa-p" | "soa-fm" | "soa-inv-101" | "cpa" | "cfa" | "own";
export type QuestionKind = "choices" | "written" | "excel" | "case" | "simulation";
export type Holds = "reading" | "questions" | "solutions" | "syllabus";
export type Doing = "read" | "explain" | "calculate" | "compare" | "write" | "make" | "review";

export type OwnDay = { from: "own"; date: string };
export type Day = { from: "calendar"; first: string } | OwnDay;

type AnyGoal = { id: string; name: string | null; materials: string[]; day: Day | null };
export type ExamGoal = AnyGoal & {
  kind: "exam";
  choice: ExamChoice;
  profile: string | null;
  part: string | null;
  pathway: string | null;
  registered: boolean;
};
export type BookGoal = AnyGoal & { kind: "book" };
export type Step = {
  id: string;
  do: Doing;
  task: string;
  done_when: string;
  minutes: number;
  effort: "light" | "hard";
  done_on: string | null;
};
export type Try = { id: string; day: string; met: string[]; remark: string };
export type WebLink = { id: string; name: string; address: string };
export type TopicGoal = AnyGoal & {
  kind: "topic";
  target: string;
  signs: string[];
  tries: Try[];
  steps: Step[];
  links: WebLink[];
  notes: string;
};
export type Goal = ExamGoal | BookGoal | TopicGoal;

export type Topic = { key: string | null; name: string; weight: [number, number] };
export type Reading = {
  book: string | null;
  chapter: number | string | null;
  sections: string | null;
  except: string[];
  until: string | null;
  note: string | null;
  title: string | null;
  background: boolean;
  outcomes: string[];
};
export type Profile = {
  id: string;
  choice: ExamChoice;
  name: string;
  source: string | null;
  kinds: QuestionKind[];
  questions: number | null;
  choices: number | null;
  cases: number | null;
  written_sets: number | null;
  minutes: number | null;
  points: number | null;
  topics: Topic[];
  parts: { name: string; group: string | null; multiple_choice: number | null; simulations: number | null }[];
  pathways: string[];
  sittings: { first: string; last: string; register_until: string | null }[];
  // only the exams that come with the app have these
  edition?: string;
  checked_on?: string;
  calendar?: string | null;
  sittings_note?: string | null;
  question_files?: { questions: string; solutions: string } | null;
  scope?: { note: string | null; books: Record<string, string>; readings: Reading[] } | null;
  to_confirm?: string[];
};

export type Offer = {
  first: string;
  last: string;
  register_until: string | null;
  registration: "open" | "closed" | "unknown";
};
export type DateFacts = { day: string; days_left: number; own: boolean; sitting: Offer | null; listed: boolean };
export type StoredFile = { id: string; file: string; holds: Holds; size: number };
export type GoalView = {
  goal: Goal;
  revision: number;
  archived: boolean;
  title: string;
  date: DateFacts | null;
  open: string[];
};
export type GoalPage = GoalView & {
  files: StoredFile[];
  exam: Profile | null;
  example: Profile | null;
  editions: { id: string; name: string; edition: string; level: number | null }[];
  offers: Offer[];
  topic_missing: boolean;
  notice: string | null;
};
export type TopicChange = { before: Topic | null; after: Topic | null };
export type Farewell = { goes: string[]; stays: string[] };

/** The server said no. `message` is meant for you. */
export class Refused extends Error {
  constructor(
    message: string,
    readonly problems: Record<string, string> = {}, // by the name of the field, such as topics.0.weight
    readonly now?: unknown, // what is stored, if another window was faster
    readonly changes?: TopicChange[], // what another edition changes, before you confirm it
  ) {
    super(message);
  }
}

function inWords(problems: Record<string, string>): string {
  return Object.entries(problems)
    .map(([field, problem]) => {
      const name = field.split(".").filter((part) => !/^\d+$/.test(part)).pop() ?? field;
      return `${name.replaceAll("_", " ")}: ${problem}`;
    })
    .join(" · ");
}

async function ask<T>(method: string, path: string, body?: unknown, headers?: Record<string, string>): Promise<T> {
  let answer: Response;
  try {
    answer = await fetch(`/v1/${path}`, {
      method,
      body: body === undefined || body instanceof Blob ? body : JSON.stringify(body),
      headers: headers ?? (body === undefined ? {} : { "Content-Type": "application/json" }),
    });
  } catch {
    throw new Refused("The app doesn't answer. Is it still running in the Terminal?");
  }
  if (answer.status === 204) return undefined as T;
  const said = await answer.json().catch(() => ({}));
  if (answer.ok) return said as T;
  if (said.problems) throw new Refused(inWords(said.problems), said.problems);
  if (said.now) throw new Refused("This was changed in another window, so your change wasn't saved.", {}, said.now);
  if (said.changes) throw new Refused("Another edition changes something.", {}, undefined, said.changes);
  throw new Refused(said.message ?? "Something went wrong in the app. The Terminal says more.");
}

export const newId = (kind: string) => `${kind}-${crypto.randomUUID()}`;

export type Command = { revision: number; fields?: object; archived?: boolean; confirmed?: boolean };

export const api = {
  goals: () => ask<GoalView[]>("GET", "goals"),
  goal: (id: string) => ask<GoalPage>("GET", `goals/${id}`),
  addGoal: (choices: object) => ask<GoalPage>("POST", "goals", { id: newId("g"), ...choices }),
  changeGoal: (id: string, command: Command) => ask<GoalPage>("PATCH", `goals/${id}`, command),
  whatWouldGo: (id: string) => ask<Farewell>("GET", `goals/${id}/deletion`),
  deleteGoal: (id: string) => ask<void>("DELETE", `goals/${id}`),
  addExam: (facts: object) => ask<Profile>("POST", "profiles", { id: newId("own"), ...facts }),
  changeExam: (seen: Profile, facts: object) => ask<Profile>("PUT", `profiles/${seen.id}`, { seen, facts }),
  addFile: (file: File, holds?: Holds) =>
    ask<{ file: StoredFile; book_goals: string[] }>("POST", `materials${holds ? `?holds=${holds}` : ""}`, file, {
      "X-File-Name": encodeURIComponent(file.name),
    }),
};
