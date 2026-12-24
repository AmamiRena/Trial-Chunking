import { useState } from "react";
import { api, type ExamGoal, type Farewell, type GoalPage, type TopicGoal } from "../api";
import { useGoal, type Change } from "../useGoal";
import { BookPage } from "./BookPage";
import { ExamPage } from "./ExamPage";
import { Line, Problem, Screen } from "./parts";
import { TopicPage } from "./TopicPage";

/** The page of a goal. What is the same for all three kinds stands here. */
export function GoalScreen({ id }: { id: string }) {
  const { page, problem, question, change, dropQuestion } = useGoal(id);
  if (!page) return <Screen title={problem ? "Not found" : "…"}>{<Problem>{problem}</Problem>}</Screen>;
  const { goal } = page;
  return (
    <Screen key="page" title={page.title}>
      {page.archived && (
        <div className="ask">
          <p>This goal is in the archive.</p>
          <button onClick={() => change({}, { archived: false })}>Bring it back</button>
        </div>
      )}
      <div className="notice">
        <Problem>{problem}</Problem>
      </div>
      {page.notice && (
        <p className="ask" role="status">
          {page.notice}
        </p>
      )}
      {goal.kind === "exam" && (
        <ExamPage
          page={page}
          goal={goal}
          change={change as Change<ExamGoal>}
          question={question}
          dropQuestion={dropQuestion}
        />
      )}
      {goal.kind === "book" && <BookPage page={page} change={change} />}
      {goal.kind === "topic" && <TopicPage page={page} goal={goal} change={change as Change<TopicGoal>} />}
      <Manage page={page} change={change} />
    </Screen>
  );
}

function Manage({ page, change }: { page: GoalPage; change: ReturnType<typeof useGoal>["change"] }) {
  const [renaming, setRenaming] = useState(false);
  const [farewell, setFarewell] = useState<Farewell>();
  const [problem, setProblem] = useState<string>();
  const { id, name } = page.goal;
  const trying = (action: () => Promise<void>) => action().catch((e: Error) => setProblem(e.message));

  return (
    <footer>
      <Problem>{problem}</Problem>
      {renaming ? (
        <Line
          label="Name of this goal"
          placeholder="Leave it empty for the usual name"
          button="Save name"
          value={name ?? page.title}
          empty
          save={async (text) => {
            const saved = await change({ name: text || null });
            if (saved) setRenaming(false);
            return saved;
          }}
        />
      ) : farewell ? (
        <div className="ask" role="alertdialog" aria-label="Delete this goal">
          <p>
            <strong>Delete “{page.title}” for good?</strong>
          </p>
          {farewell.goes.length > 0 && <p>This goes with it: {farewell.goes.join(", ")}.</p>}
          {farewell.stays.length > 0 && <p>This stays: {farewell.stays.join(", ")}.</p>}
          {page.files.length > 0 && <p>The files you chose on this computer aren't touched.</p>}
          <div className="pick">
            <button
              className="danger"
              onClick={() =>
                trying(async () => {
                  await api.deleteGoal(id);
                  location.hash = "#/";
                })
              }
            >
              Delete for good
            </button>
            <button autoFocus onClick={() => setFarewell(undefined)}>
              Keep it
            </button>
          </div>
        </div>
      ) : (
        <div className="pick">
          <button onClick={() => setRenaming(true)}>Rename</button>
          {!page.archived && <button onClick={() => change({}, { archived: true })}>Archive</button>}
          <button onClick={() => trying(async () => setFarewell(await api.whatWouldGo(id)))}>Delete …</button>
        </div>
      )}
    </footer>
  );
}
