export type Team = {
  code: string;
  name: string;
  /** Official primary colour. */
  primary: string;
  /** Text colour readable (>= 4.5:1) on `primary`. */
  text: string;
};

const WHITE = "#FFFFFF";
const INK = "#111111";
const BLACK = "#000000";

export const TEAMS: Team[] = [
  { code: "MI", name: "Mumbai Indians", primary: "#0A4DA2", text: WHITE },
  { code: "CSK", name: "Chennai Super Kings", primary: "#F9C80E", text: INK },
  { code: "RCB", name: "Royal Challengers Bengaluru", primary: "#D1171B", text: WHITE },
  { code: "KKR", name: "Kolkata Knight Riders", primary: "#3A225D", text: WHITE },
  { code: "DC", name: "Delhi Capitals", primary: "#17479E", text: WHITE },
  { code: "SRH", name: "Sunrisers Hyderabad", primary: "#F26522", text: INK },
  { code: "RR", name: "Rajasthan Royals", primary: "#EA1A85", text: BLACK },
  { code: "PK", name: "Punjab Kings", primary: "#D71920", text: WHITE },
  { code: "LSG", name: "Lucknow Super Giants", primary: "#00A6E0", text: INK },
  { code: "GT", name: "Gujarat Titans", primary: "#1B2133", text: WHITE },
];

export const TEAM_BY_CODE: Record<string, Team> = Object.fromEntries(
  TEAMS.map((t) => [t.code, t]),
);
