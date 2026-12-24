/** Dates and numbers as the screens write them. */

import type { DateFacts } from "./api";

const LONG = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });

export const date = (day: string) => LONG.format(new Date(day));
export const dates = (first: string, last: string) =>
  first === last ? date(first) : LONG.formatRange(new Date(first), new Date(last));

/** The date on this computer, as the server writes it. */
export function today(): string {
  const now = new Date();
  const two = (n: number) => String(n).padStart(2, "0");
  return `${now.getFullYear()}-${two(now.getMonth() + 1)}-${two(now.getDate())}`;
}

export const count = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

export function daysLeft({ days_left }: DateFacts): string {
  if (days_left === 0) return "today";
  return days_left > 0 ? `${count(days_left, "day")} left` : `${count(-days_left, "day")} ago`;
}

export function time(minutes: number): string {
  const hours = Math.floor(minutes / 60);
  const rest = minutes % 60;
  return [hours && count(hours, "hour"), rest && count(rest, "minute")].filter(Boolean).join(" ");
}

export function size(bytes: number): string {
  const mb = bytes / 1024 / 1024;
  return mb >= 1 ? `${mb.toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1024))} KB`;
}
