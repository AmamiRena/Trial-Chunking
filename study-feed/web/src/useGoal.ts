import { useCallback, useEffect, useRef, useState } from "react";
import { api, Refused, type Goal, type GoalPage, type TopicChange } from "./api";

/** Stores new values. False if that failed: then the reason is shown, and what you typed should stay. */
export type Change<G> = (
  fields: Partial<G> | ((goal: G) => Partial<G>),
  more?: { archived?: boolean; confirmed?: boolean },
) => Promise<boolean>;

export type EditionQuestion = { profile: string; changes: TopicChange[] };

/** A goal and its changes. They are sent one after the other, so that two quick clicks don't get in each other's way. */
export function useGoal(id: string) {
  const [page, setPage] = useState<GoalPage>();
  const [problem, setProblem] = useState<string>();
  const [question, setQuestion] = useState<EditionQuestion>();
  const latest = useRef<GoalPage>(undefined);
  const queue = useRef<Promise<unknown>>(Promise.resolve());

  const show = useCallback((now: GoalPage) => {
    latest.current = now;
    setPage(now);
  }, []);

  useEffect(() => {
    let here = true;
    api.goal(id).then(
      (now) => here && show(now),
      (e: Refused) => here && setProblem(e.message),
    );
    return () => {
      here = false;
    };
  }, [id, show]);

  const change = useCallback<Change<Goal>>(
    (fields, more = {}) => {
      const send = async () => {
        const old = latest.current;
        if (!old) return false;
        const changed = typeof fields === "function" ? fields(old.goal) : fields;
        try {
          show(await api.changeGoal(id, { revision: old.revision, fields: changed, ...more }));
          setProblem(undefined);
          setQuestion(undefined);
          return true;
        } catch (e) {
          if (!(e instanceof Refused)) throw e;
          if (e.changes && "profile" in changed && changed.profile) {
            setQuestion({ profile: changed.profile, changes: e.changes });
            setProblem(undefined);
            return false;
          }
          if (e.now) show(e.now as GoalPage);
          setProblem(e.message);
          return false;
        }
      };
      const sent = queue.current.then(send);
      queue.current = sent.catch(() => undefined);
      return sent;
    },
    [id, show],
  );

  return { page, problem, question, change, dropQuestion: () => setQuestion(undefined) };
}
