/** Small pieces that several screens use. */

import { useEffect, useRef, useState, type ReactNode } from "react";

export function Screen({ title, children }: { title: string; children: ReactNode }) {
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => heading.current?.focus(), []); // so that a screen reader starts here after a click
  useEffect(() => {
    document.title = title === "Study Feed" ? title : `${title} · Study Feed`;
  }, [title]);
  return (
    <main>
      {title !== "Study Feed" && (
        <nav>
          <a href="#/">← Study Feed</a>
        </nav>
      )}
      <h1 ref={heading} tabIndex={-1}>
        {title}
      </h1>
      {children}
    </main>
  );
}

export function Problem({ children }: { children?: ReactNode }) {
  return children ? (
    <p className="problem" role="alert">
      {children}
    </p>
  ) : null;
}

/** Leads to another website, and says so by its arrow. */
export function Out({ to, children }: { to: string; children: ReactNode }) {
  return (
    <a href={to} target="_blank" rel="noreferrer">
      {children} ↗
    </a>
  );
}

/** One of several, chosen with a click. */
export function Pick<V extends string>(props: {
  label: string;
  options: { value: V; name: string; hint?: string }[];
  chosen: V | null;
  pick: (value: V) => void;
}) {
  return (
    <div className="pick" role="group" aria-label={props.label}>
      {props.options.map(({ value, name, hint }) => (
        <button key={value} type="button" aria-pressed={value === props.chosen} onClick={() => props.pick(value)}>
          {name}
          {hint && <small>{hint}</small>}
        </button>
      ))}
    </div>
  );
}

/** One line of text with its button. It's emptied when `save` went well, unless it began with a value. */
export function Line(props: {
  label: string;
  button: string;
  value?: string;
  placeholder?: string;
  empty?: boolean; // nothing may be entered, too
  save: (text: string) => Promise<boolean>;
}) {
  const [text, setText] = useState(props.value ?? "");
  const [busy, setBusy] = useState(false);
  return (
    <form
      className="line"
      onSubmit={async (e) => {
        e.preventDefault();
        if (busy) return;
        setBusy(true);
        const saved = await props.save(text.trim());
        setBusy(false);
        if (saved && props.value === undefined) setText("");
      }}
    >
      <input
        aria-label={props.label}
        placeholder={props.placeholder}
        value={text}
        onChange={(e) => setText(e.target.value)}
      />
      <button disabled={busy || (!props.empty && !text.trim())}>{props.button}</button>
    </form>
  );
}

/** A button that opens the dialog of the system for choosing a file. */
export function FileButton(props: { children: ReactNode; busy: boolean; take: (file: File) => void }) {
  return (
    <label className="button" aria-disabled={props.busy}>
      {props.busy ? "Adding the file …" : props.children}
      <input
        type="file"
        accept=".pdf,.html,.htm,.epub"
        disabled={props.busy}
        onChange={(e) => {
          const file = e.target.files?.[0];
          e.target.value = ""; // the same file can be chosen again
          if (file) props.take(file);
        }}
      />
    </label>
  );
}
