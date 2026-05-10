import { useState, useCallback } from 'react';
import { getBcp47 } from '../utils/languages';

export function useTTS() {
  const [speaking, setSpeaking] = useState(false);

  const speak = useCallback((text, lang) => {
    if (!text) return;
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang  = getBcp47(lang);
    u.rate  = 0.95;
    const voices = window.speechSynthesis.getVoices();
    const match  = voices.find(v => v.lang.startsWith(u.lang.slice(0, 2)));
    if (match) u.voice = match;
    u.onstart = () => setSpeaking(true);
    u.onend   = () => setSpeaking(false);
    u.onerror = () => setSpeaking(false);
    window.speechSynthesis.speak(u);
  }, []);

  const stop = useCallback(() => {
    window.speechSynthesis.cancel();
    setSpeaking(false);
  }, []);

  return { speaking, speak, stop };
}
