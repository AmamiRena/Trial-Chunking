import { useState } from "react";
import { api, type Goal, type GoalPage, type Holds } from "../api";
import type { Change } from "../useGoal";
import { size } from "../words";
import { FileButton, Problem } from "./parts";

const HOLDS: Record<Holds, string> = {
  reading: "Text to read",
  questions: "Questions",
  solutions: "Solutions",
  syllabus: "Syllabus",
};

/** The files of a goal. The app keeps its own copy of each, once. */
export function Files({ page, change }: { page: GoalPage; change: Change<Goal> }) {
  const [holds, setHolds] = useState<Holds>("reading");
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string>();
  const [leaving, setLeaving] = useState<string>();

  async function add(file: File) {
    setBusy(true);
    setProblem(undefined);
    try {
      const { id } = (await api.addFile(file, holds)).file;
      await change(({ materials }) => ({ materials: [...materials.filter((other) => other !== id), id] }));
    } catch (e) {
      setProblem((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section aria-labelledby="files">
      <h2 id="files">Your files</h2>
      {page.files.length > 0 && (
        <ul className="rows">
          {page.files.map((file) => (
            <li key={file.id}>
              <span>
                {file.file}{" "}
                <span className="quiet">
                  · {HOLDS[file.holds]} · {size(file.size)}
                </span>
              </span>
              {leaving === file.id ? (
                <span className="pick">
                  <span>The app's copy is deleted unless another goal uses it. Yours stays.</span>
                  <button
                    className="danger"
                    onClick={() => change(({ materials }) => ({ materials: materials.filter((id) => id !== file.id) }))}
                  >
                    Remove {file.file}
                  </button>
                  <button onClick={() => setLeaving(undefined)}>Keep it</button>
                </span>
              ) : (
                <button className="small" aria-label={`Remove ${file.file} …`} onClick={() => setLeaving(file.id)}>
                  Remove …
                </button>
              )}
            </li>
          ))}
        </ul>
      )}
      <Problem>{problem}</Problem>
      <div className="line">
        <label>
          It holds{" "}
          <select value={holds} onChange={(e) => setHolds(e.target.value as Holds)}>
            {Object.entries(HOLDS).map(([value, name]) => (
              <option key={value} value={value}>
                {name}
              </option>
            ))}
          </select>
        </label>
        <FileButton busy={busy} take={add}>
          Add a PDF, HTML or EPUB file
        </FileButton>
      </div>
      <p className="quiet">The app stores a copy on this computer. It can't open files for reading yet.</p>
    </section>
  );
}
