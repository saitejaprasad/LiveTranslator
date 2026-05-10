import { useState, useRef, useCallback, useEffect } from 'react';
import { getBcp47 } from '../utils/languages';

export function useVoiceInput({ onFinal, language = 'English' }) {
  const [isListening, setIsListening] = useState(false);
  const [interim,     setInterim]     = useState('');
  const [supported,   setSupported]   = useState(false);
  const [volume,      setVolume]      = useState(0);

  const recRef    = useRef(null);
  const rafRef    = useRef(null);
  const audioRef  = useRef(null);
  const streamRef = useRef(null);

  useEffect(() => {
    setSupported(!!(window.SpeechRecognition || window.webkitSpeechRecognition));
    return () => { stopVolume(); };
  }, []);

  function stopVolume() {
    if (rafRef.current)    cancelAnimationFrame(rafRef.current);
    if (streamRef.current) streamRef.current.getTracks().forEach(t => t.stop());
    if (audioRef.current)  try { audioRef.current.close(); } catch {}
    setVolume(0);
  }

  async function startVolume() {
    try {
      streamRef.current   = await navigator.mediaDevices.getUserMedia({ audio: true });
      audioRef.current    = new AudioContext();
      const analyser      = audioRef.current.createAnalyser();
      analyser.fftSize    = 256;
      audioRef.current.createMediaStreamSource(streamRef.current).connect(analyser);
      const data = new Uint8Array(analyser.frequencyBinCount);
      const tick = () => {
        analyser.getByteFrequencyData(data);
        const avg = data.reduce((a, b) => a + b, 0) / data.length;
        setVolume(Math.min(100, avg * 2.2));
        rafRef.current = requestAnimationFrame(tick);
      };
      rafRef.current = requestAnimationFrame(tick);
    } catch { /* mic denied */ }
  }

  const start = useCallback(() => {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) return;
    const rec = new SR();
    recRef.current         = rec;
    rec.continuous         = true;
    rec.interimResults     = true;
    rec.lang               = getBcp47(language);
    rec.onstart            = () => { setIsListening(true); startVolume(); };
    rec.onend              = () => { setIsListening(false); setInterim(''); stopVolume(); };
    rec.onerror            = (e) => { if (e.error !== 'aborted') console.warn(e.error); };
    rec.onresult           = (e) => {
      let fin = '', int = '';
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const t = e.results[i][0].transcript;
        e.results[i].isFinal ? (fin += t + ' ') : (int += t);
      }
      setInterim(int);
      if (fin.trim()) { setInterim(''); onFinal?.(fin.trim()); }
    };
    rec.start();
  }, [language, onFinal]);

  const stop = useCallback(() => {
    recRef.current?.stop();
    stopVolume();
    setIsListening(false);
    setInterim('');
  }, []);

  const toggle = useCallback(() => {
    isListening ? stop() : start();
  }, [isListening, start, stop]);

  return { isListening, interim, supported, volume, start, stop, toggle };
}
