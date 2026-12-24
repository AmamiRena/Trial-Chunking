import { useEffect, useRef, useState } from "react";

const PAUSE = 1000; // milliseconds without typing, after which the notes are saved

/** Notes that save themselves. If that fails, what you typed stays here. */
export function Notes({ stored, save }: { stored: string; save: (text: string) => Promise<boolean> }) {
  const [text, setText] = useState(stored);
  const [state, setState] = useState<"saved" | "typing" | "failed">("saved");
  const last = useRef({ text, state, save });
  last.current = { text, state, save };

  async function store() {
    const sent = last.current.text;
    const saved = await last.current.save(sent);
    if (last.current.text === sent || !saved) setState(saved ? "saved" : "failed");
  }

  useEffect(() => {
    if (state !== "typing") return;
    const timer = setTimeout(store, PAUSE);
    return () => clearTimeout(timer);
  }, [text, state]);

  useEffect(() => {
    const leave = () => {
      if (last.current.state === "typing") last.current.save(last.current.text);
    };
    addEventListener("pagehide", leave);
    return () => {
      removeEventListener("pagehide", leave);
      leave();
    };
  }, []);

  return (
    <>
      <textarea
        aria-label="Your notes"
        rows={6}
        value={text}
        onChange={(e) => {
          setText(e.target.value);
          setState("typing");
        }}
        onBlur={() => state === "typing" && store()}
      />
      {state === "failed" ? (
        <div className="ask" role="alert">
          <p>These notes aren't saved. What you typed is still here.</p>
          {stored !== text && stored && (
            <details>
              <summary>What is stored</summary>
              <pre>{stored}</pre>
            </details>
          )}
          <div className="pick">
            <button onClick={store}>Save mine</button>
            <button
              onClick={() => {
                setText(stored);
                setState("saved");
              }}
            >
              Take the stored ones
            </button>
          </div>
        </div>
      ) : (
        <p className="quiet" role="status">
          {state === "typing" ? "Saving …" : text && "Saved"}
        </p>
      )}
    </>
  );
}
