import { loadMatchData } from "./initialData";
import { MatchWithGround } from "./MatchWithGround";

export default async function Home() {
  return <MatchWithGround initialData={await loadMatchData()} />;
}
