import { createContext, useContext, useEffect, useState } from "react";
import type { ReactNode } from "react";

type Language = "en" | "hi";

const LanguageContext = createContext<{
  language: Language;
  toggleLanguage: () => void;
} | null>(null);

export function LanguageProvider({ children }: { children: ReactNode }) {
  const [language, setLanguage] = useState<Language>(() =>
    localStorage.getItem("mathmitra_language") === "hi" ? "hi" : "en",
  );

  useEffect(() => {
    document.documentElement.lang = language;
    localStorage.setItem("mathmitra_language", language);
  }, [language]);

  return (
    <LanguageContext.Provider
      value={{
        language,
        toggleLanguage: () =>
          setLanguage((current) => current === "en" ? "hi" : "en"),
      }}
    >
      {children}
    </LanguageContext.Provider>
  );
}

export function useLanguage() {
  const context = useContext(LanguageContext);
  if (!context) {
    throw new Error("useLanguage must be used within LanguageProvider.");
  }
  return context;
}

export function LanguageSwitcher() {
  const { language, toggleLanguage } = useLanguage();
  return (
    <button
      className="language-toggle"
      type="button"
      aria-label={language === "en" ? "Switch language to Hindi" : "Switch language to English"}
      onClick={toggleLanguage}
    >
      {language === "en" ? "हिंदी" : "English"}
    </button>
  );
}
