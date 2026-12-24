import { useState } from "react";
import type { Day, GoalPage, Offer } from "../api";
import { date, dates, daysLeft } from "../words";

function registration({ registration, register_until }: Offer): string {
  if (registration === "unknown") return "last day to register not known";
  if (registration === "open") return `register until ${date(register_until!)}`;
  return register_until ? `registration ended on ${date(register_until)}` : "registration has ended";
}

/** An official sitting, your own date, or none. */
export function Dates(props: {
  page: GoalPage;
  save: (day: Day | null) => Promise<boolean>;
  registered?: boolean;
  setRegistered?: (registered: boolean) => void;
}) {
  const { date: facts, offers, goal, exam } = props.page;
  const chosen = goal.day?.from === "calendar" ? goal.day.first : null;
  return (
    <section aria-labelledby="date">
      <h2 id="date">Date</h2>
      {facts ? (
        <p>
          <strong>{date(facts.day)}</strong> · {daysLeft(facts)}
          {facts.own && exam && " · your own date"}
          {facts.sitting && !facts.own && facts.sitting.first !== facts.sitting.last && (
            <span className="quiet"> · the first day of the sitting counts until you enter your appointment</span>
          )}
        </p>
      ) : (
        <p className="quiet">None yet.</p>
      )}
      {facts && !facts.listed && (
        <p className="problem">This sitting isn't in the list any more. Please look at the official dates.</p>
      )}
      {facts?.sitting && (
        <label className="tick">
          <input
            type="checkbox"
            checked={props.registered}
            onChange={(e) => props.setRegistered?.(e.target.checked)}
          />
          I am registered
          {!props.registered && <span className="quiet"> · {registration(facts.sitting)}</span>}
        </label>
      )}

      {goal.kind === "exam" && goal.choice === "own" ? (
        <a href={`#/goal/${goal.id}/facts`}>{facts ? "Change the date" : "Enter a date"}</a>
      ) : (
        <>
          {offers.length > 0 && (
            <ul className="sittings">
              {offers.map((offer) => (
                <li key={offer.first}>
                  <button
                    aria-pressed={offer.first === chosen}
                    onClick={() => props.save({ from: "calendar", first: offer.first })}
                  >
                    {dates(offer.first, offer.last)}
                  </button>
                  <span className={offer.registration === "closed" ? "closed" : "quiet"}>{registration(offer)}</span>
                </li>
              ))}
            </ul>
          )}
          <OwnDate key={goal.day?.from === "own" ? goal.day.date : ""} page={props.page} save={props.save} />
        </>
      )}
      {exam?.sittings_note && <p className="quiet">{exam.sittings_note}</p>}
    </section>
  );
}

function OwnDate({ page, save }: { page: GoalPage; save: (day: Day | null) => Promise<boolean> }) {
  const { day } = page.goal;
  const [text, setText] = useState(day?.from === "own" ? day.date : "");
  return (
    <form
      className="line"
      onSubmit={(e) => {
        e.preventDefault();
        save({ from: "own", date: text });
      }}
    >
      <label>
        Your own date <input type="date" value={text} onChange={(e) => setText(e.target.value)} />
      </label>
      <button disabled={!text}>Use it</button>
      {day && (
        <button type="button" onClick={() => save(null)}>
          No date
        </button>
      )}
    </form>
  );
}
