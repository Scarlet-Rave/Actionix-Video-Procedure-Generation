// Round the whole duration first so seconds correctly carry into minutes.
export function draftTime(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return "Not available";
  const tenths = Math.round(seconds * 10);
  return `${String(Math.floor(tenths / 600)).padStart(2, "0")}:${String(Math.floor(tenths % 600 / 10)).padStart(2, "0")}.${tenths % 10}`;
}
