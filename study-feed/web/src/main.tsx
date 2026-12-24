import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";
import { GoalScreen } from "./ui/GoalScreen";
import { OtherExam } from "./ui/OtherExam";
import { Start } from "./ui/Start";

function useAddress() {
  const [address, setAddress] = useState(location.hash);
  useEffect(() => {
    const follow = () => {
      setAddress(location.hash);
      scrollTo(0, 0);
    };
    addEventListener("hashchange", follow);
    return () => removeEventListener("hashchange", follow);
  }, []);
  return address;
}

function App() {
  const [, screen, id, more] = useAddress().split("/");
  if (screen === "other-exam") return <OtherExam key="new" />;
  if (screen === "goal" && id) return more === "facts" ? <OtherExam key={id} goal={id} /> : <GoalScreen key={id} id={id} />;
  return <Start />;
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
