import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App.jsx";
import { appliquerTheme, lireTheme } from "./theme.js";
import "@fontsource-variable/inter";
import "@fontsource-variable/jetbrains-mono";
import "./styles.css";

appliquerTheme(lireTheme());   // avant le premier rendu : pas de flash de thème

createRoot(document.getElementById("root")).render(
  <StrictMode>
    <App />
  </StrictMode>
);
