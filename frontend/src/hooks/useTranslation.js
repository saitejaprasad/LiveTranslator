import { useState, useRef, useCallback } from 'react';

export function useTranslation() {
  const [translation, setTranslation]   = useState('');
  const [status, setStatus]             = useState('idle');
  const [detectedLang, setDetectedLang] = useState(null);
  const [error, setError]               = useState(null);

  const debounceRef = useRef(null);
  const abortRef    = useRef(null);

  const translate = useCallback(async (text, fromLang, toLang) => {
    if (!text?.trim()) return;
    if (abortRef.current) abortRef.current.abort();
    abortRef.current = new AbortController();

    setStatus('loading');
    setTranslation('');
    setDetectedLang(null);
    setError(null);

    try {
      const res = await fetch('/api/translate/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, fromLang, toLang }),
        signal: abortRef.current.signal,
      });

      if (!res.ok) throw new Error(`HTTP ${res.status}`);

      const reader  = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer    = '';
      let started   = false;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';

        for (const line of lines) {
          if (line.startsWith('event:')) continue;
          if (!line.startsWith('data:')) continue;
          const raw = line.slice(5).trim();
          try {
            const parsed = JSON.parse(raw);
            if (parsed.lang)   setDetectedLang(parsed.lang);
            if (parsed.token) {
              if (!started) { setStatus('streaming'); started = true; }
              setTranslation(p => p + parsed.token);
            }
            if (parsed.status === 'complete') setStatus('done');
            if (parsed.error) { setError(parsed.error); setStatus('error'); }
          } catch {}
        }
      }
      setStatus('done');
    } catch (err) {
      if (err.name === 'AbortError') return;
      setError(err.message);
      setStatus('error');
    }
  }, []);

  const debouncedTranslate = useCallback((text, from, to, delay = 700) => {
    clearTimeout(debounceRef.current);
    debounceRef.current = setTimeout(() => translate(text, from, to), delay);
  }, [translate]);

  const reset = useCallback(() => {
    if (abortRef.current) abortRef.current.abort();
    clearTimeout(debounceRef.current);
    setTranslation(''); setStatus('idle'); setError(null); setDetectedLang(null);
  }, []);

  return { translation, status, detectedLang, error, translate, debouncedTranslate, reset };
}
