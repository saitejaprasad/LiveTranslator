import React, { useState, useCallback, useEffect } from "react";
import "./index.css";
import { LANGUAGES, getBcp47 } from "./utils/languages.js";
import { useTranslation } from "./hooks/useTranslation.js";
import { useVoiceInput } from "./hooks/useVoiceInput.js";
import { useTTS } from "./hooks/useTTS.js";

// ── tiny reusable button ──────────────────────────────────────────────────────
function Btn({
  onClick,
  children,
  active,
  color = "var(--accent)",
  disabled,
  title,
  style = {},
}) {
  const [h, sH] = useState(false);
  return (
    <button
      onClick={onClick}
      title={title}
      disabled={disabled}
      onMouseEnter={() => sH(true)}
      onMouseLeave={() => sH(false)}
      style={{
        background: active
          ? `${color}18`
          : h
          ? "var(--surface3)"
          : "transparent",
        border: `1px solid ${
          active ? color : h ? "var(--border2)" : "var(--border)"
        }`,
        color: active ? color : h ? "var(--text)" : "var(--text-soft)",
        fontFamily: "var(--mono)",
        fontSize: "0.68rem",
        letterSpacing: "0.05em",
        padding: "5px 12px",
        borderRadius: "6px",
        cursor: disabled ? "not-allowed" : "pointer",
        opacity: disabled ? 0.4 : 1,
        transition: "all 0.15s",
        display: "flex",
        alignItems: "center",
        gap: "5px",
        ...style,
      }}
    >
      {children}
    </button>
  );
}

// ── language select ───────────────────────────────────────────────────────────
function LangSelect({ value, onChange, includeAuto, label }) {
  return (
    <div
      style={{ flex: 1, display: "flex", flexDirection: "column", gap: "5px" }}
    >
      <span
        style={{
          fontFamily: "var(--mono)",
          fontSize: "0.56rem",
          letterSpacing: "0.18em",
          textTransform: "uppercase",
          color: "var(--text-muted)",
        }}
      >
        {label}
      </span>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        style={{
          appearance: "none",
          background: "var(--surface2)",
          border: "1px solid var(--border)",
          borderRadius: "8px",
          color: "var(--text)",
          fontSize: "0.85rem",
          fontWeight: 500,
          padding: "9px 34px 9px 12px",
          cursor: "pointer",
          outline: "none",
          backgroundImage: `url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='10' height='6'%3E%3Cpath d='M1 1l4 4 4-4' stroke='%233d4e6a' stroke-width='1.5' fill='none' stroke-linecap='round'/%3E%3C/svg%3E")`,
          backgroundRepeat: "no-repeat",
          backgroundPosition: "right 12px center",
          transition: "border-color 0.2s",
        }}
        onFocus={(e) => (e.target.style.borderColor = "var(--accent)")}
        onBlur={(e) => (e.target.style.borderColor = "var(--border)")}
      >
        {includeAuto && (
          <option value="auto" style={{ background: "#0d1120" }}>
            🔍 Auto Detect
          </option>
        )}
        {LANGUAGES.map((l) => (
          <option key={l.code} value={l.code} style={{ background: "#0d1120" }}>
            {l.label}
          </option>
        ))}
      </select>
    </div>
  );
}

// ── animated voice waveform ───────────────────────────────────────────────────
function VoiceWave({ active, volume }) {
  const bars = [0.3, 0.6, 1, 0.7, 0.4, 0.8, 1, 0.6, 0.3, 0.7, 0.9, 0.5, 0.3];
  return (
    <span
      style={{
        display: "flex",
        alignItems: "center",
        gap: "2px",
        height: "18px",
      }}
    >
      {bars.map((h, i) => (
        <span
          key={i}
          style={{
            display: "inline-block",
            width: "2.5px",
            background: active ? "var(--pink)" : "var(--text-muted)",
            borderRadius: "2px",
            height: "100%",
            transformOrigin: "center",
            animation: active
              ? `wave ${0.35 + i * 0.05}s ease-in-out infinite alternate`
              : "none",
            animationDelay: `${i * 0.045}s`,
            transform: active
              ? `scaleY(${Math.max(0.2, h * (0.3 + volume / 150))})`
              : `scaleY(${h * 0.15})`,
            transition: "background 0.2s",
          }}
        />
      ))}
    </span>
  );
}

// ── skeleton loader ───────────────────────────────────────────────────────────
function Skeleton() {
  return (
    <div style={{ padding: "4px 0" }}>
      {[75, 92, 58].map((w, i) => (
        <div
          key={i}
          style={{
            height: "1.1em",
            borderRadius: "5px",
            marginBottom: "10px",
            width: `${w}%`,
            background:
              "linear-gradient(90deg, var(--surface2) 25%, rgba(56,189,248,0.06) 50%, var(--surface2) 75%)",
            backgroundSize: "200% 100%",
            animation: "shimmer 1.3s infinite",
          }}
        />
      ))}
    </div>
  );
}

// ── status dot ────────────────────────────────────────────────────────────────
function StatusDot({ status, isListening }) {
  const MAP = {
    idle: { c: "var(--text-dim)", t: "idle" },
    loading: { c: "var(--amber)", t: "loading model…" },
    streaming: { c: "var(--green)", t: "translating…" },
    done: { c: "var(--green)", t: "done" },
    error: { c: "var(--red)", t: "error" },
    listening: { c: "var(--pink)", t: "listening…" },
  };
  const k = isListening ? "listening" : status || "idle";
  const { c, t } = MAP[k] || MAP.idle;
  return (
    <span
      style={{
        display: "flex",
        alignItems: "center",
        gap: "6px",
        fontFamily: "var(--mono)",
        fontSize: "0.6rem",
        color: c,
        letterSpacing: "0.07em",
      }}
    >
      <span
        style={{
          width: 7,
          height: 7,
          borderRadius: "50%",
          background: c,
          boxShadow: `0 0 8px ${c}`,
          animation:
            k !== "idle" && k !== "done" ? "pulseGlow 1s infinite" : "none",
          display: "inline-block",
        }}
      />
      {t}
    </span>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
export default function App() {
  const [fromLang, setFromLang] = useState("English");
  const [toLang, setToLang] = useState("Spanish");
  const [inputMode, setInputMode] = useState("text"); // 'text' | 'voice'
  const [outputMode, setOutputMode] = useState("text"); // 'text' | 'voice'
  const [inputText, setInputText] = useState("");
  const [autoSpeak, setAutoSpeak] = useState(false);
  const [copied, setCopied] = useState(false);
  const [serverOk, setServerOk] = useState(null);

  const {
    translation,
    status,
    detectedLang,
    error,
    debouncedTranslate,
    reset,
  } = useTranslation();
  const { speaking, speak, stop: stopTTS } = useTTS();

  // ── health check ────────────────────────────────────────────────────────
  useEffect(() => {
    fetch("/api/health")
      .then((r) => (r.ok ? setServerOk(true) : setServerOk(false)))
      .catch(() => setServerOk(false));
  }, []);

  // ── voice input ─────────────────────────────────────────────────────────
  const handleFinal = useCallback(
    (text) => {
      setInputText((prev) => {
        const next = prev ? prev + " " + text : text;
        debouncedTranslate(next, fromLang, toLang, 200);
        return next;
      });
    },
    [fromLang, toLang, debouncedTranslate]
  );

  const {
    isListening,
    interim,
    supported: voiceSupported,
    volume,
    toggle: toggleVoice,
    stop: stopVoice,
  } = useVoiceInput({ onFinal: handleFinal, language: fromLang });

  // ── auto-speak ──────────────────────────────────────────────────────────
  useEffect(() => {
    if (autoSpeak && status === "done" && translation)
      speak(translation, toLang);
  }, [status, autoSpeak]);

  const handleTextChange = (val) => {
    setInputText(val);
    if (!val.trim()) {
      reset();
      return;
    }
    debouncedTranslate(val, fromLang, toLang);
  };

  const handleFromChange = (l) => {
    setFromLang(l);
    if (inputText.trim()) debouncedTranslate(inputText, l, toLang, 0);
  };
  const handleToChange = (l) => {
    setToLang(l);
    if (inputText.trim()) debouncedTranslate(inputText, fromLang, l, 0);
  };

  const handleSwap = () => {
    if (fromLang === "auto") return;
    setFromLang(toLang);
    setToLang(fromLang);
    if (inputText.trim()) debouncedTranslate(inputText, toLang, fromLang, 0);
  };

  const handleClear = () => {
    setInputText("");
    reset();
    stopVoice();
    stopTTS();
  };

  const handleCopy = () => {
    if (!translation) return;
    navigator.clipboard.writeText(translation).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    });
  };

  const handleModeChange = (mode) => {
    setInputMode(mode);
    if (mode === "text" && isListening) stopVoice();
  };

  const displayInput = isListening
    ? inputText
      ? `${inputText} ${interim}`
      : interim
    : inputText;

  // ── detected lang badge ──────────────────────────────────────────────────
  const showDetected = fromLang === "auto" && detectedLang;

  return (
    <div
      style={{
        height: "100vh",
        display: "flex",
        flexDirection: "column",
        padding: "16px 20px 12px",
        gap: "12px",
        position: "relative",
        overflow: "hidden",
      }}
    >
      {/* BG mesh */}
      <div
        style={{
          position: "fixed",
          inset: 0,
          zIndex: -1,
          pointerEvents: "none",
          background: `
          radial-gradient(ellipse 55% 45% at 5% 8%, rgba(56,189,248,0.07) 0%, transparent 65%),
          radial-gradient(ellipse 45% 55% at 95% 92%, rgba(244,114,182,0.05) 0%, transparent 65%),
          radial-gradient(ellipse 40% 40% at 50% 50%, rgba(52,211,153,0.03) 0%, transparent 70%)
        `,
        }}
      />

      {/* HEADER */}
      <header
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          flexShrink: 0,
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
          <h1
            style={{
              fontFamily: "var(--sans)",
              fontWeight: 700,
              fontSize: "1.35rem",
              letterSpacing: "-0.02em",
              color: "var(--text)",
            }}
          >
            <span style={{ color: "var(--accent)" }}>Lingua</span>Flow
          </h1>
          <span
            style={{
              fontFamily: "var(--mono)",
              fontSize: "0.55rem",
              letterSpacing: "0.12em",
              textTransform: "uppercase",
              color: "var(--green)",
              background: "var(--green-dim)",
              border: "1px solid rgba(52,211,153,0.2)",
              padding: "2px 7px",
              borderRadius: "4px",
            }}
          >
            Local ML
          </span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: "12px" }}>
          {/* auto-speak toggle */}
          <label
            style={{
              display: "flex",
              alignItems: "center",
              gap: "7px",
              fontFamily: "var(--mono)",
              fontSize: "0.6rem",
              color: "var(--text-muted)",
              cursor: "pointer",
              userSelect: "none",
            }}
          >
            Auto-speak
            <span
              onClick={() => setAutoSpeak((v) => !v)}
              style={{
                width: 32,
                height: 17,
                borderRadius: 9,
                position: "relative",
                display: "inline-block",
                background: autoSpeak ? "var(--accent)" : "var(--surface3)",
                border: `1px solid ${
                  autoSpeak ? "var(--accent)" : "var(--border2)"
                }`,
                transition: "all 0.2s",
                cursor: "pointer",
              }}
            >
              <span
                style={{
                  position: "absolute",
                  top: 2,
                  left: autoSpeak ? 16 : 2,
                  width: 11,
                  height: 11,
                  borderRadius: "50%",
                  background: autoSpeak ? "#fff" : "var(--text-muted)",
                  transition: "left 0.2s",
                }}
              />
            </span>
          </label>

          {/* server health */}
          <span
            style={{
              fontFamily: "var(--mono)",
              fontSize: "0.58rem",
              color:
                serverOk === null
                  ? "var(--text-muted)"
                  : serverOk
                  ? "var(--green)"
                  : "var(--red)",
              display: "flex",
              alignItems: "center",
              gap: "5px",
            }}
          >
            <span
              style={{
                width: 6,
                height: 6,
                borderRadius: "50%",
                background: "currentColor",
                display: "inline-block",
                boxShadow: "0 0 6px currentColor",
                animation: serverOk ? "pulseGlow 2.5s infinite" : "none",
              }}
            />
            {serverOk === null
              ? "connecting…"
              : serverOk
              ? "ML server ready"
              : "server offline"}
          </span>
        </div>
      </header>

      {/* LANG BAR */}
      <div
        style={{
          display: "flex",
          alignItems: "flex-end",
          gap: "10px",
          flexShrink: 0,
        }}
      >
        <LangSelect
          label="Input Language"
          value={fromLang}
          onChange={handleFromChange}
          includeAuto
        />
        <button
          onClick={handleSwap}
          disabled={fromLang === "auto"}
          title="Swap languages"
          style={{
            flexShrink: 0,
            marginBottom: 1,
            width: 36,
            height: 36,
            borderRadius: "50%",
            background: "var(--surface2)",
            border: "1px solid var(--border)",
            color: "var(--text-soft)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            fontSize: "1rem",
            cursor: fromLang === "auto" ? "not-allowed" : "pointer",
            opacity: fromLang === "auto" ? 0.35 : 1,
            transition: "all 0.25s",
          }}
          onMouseEnter={(e) => {
            if (fromLang !== "auto") {
              e.currentTarget.style.borderColor = "var(--accent)";
              e.currentTarget.style.transform = "rotate(180deg)";
            }
          }}
          onMouseLeave={(e) => {
            e.currentTarget.style.borderColor = "var(--border)";
            e.currentTarget.style.transform = "rotate(0)";
          }}
        >
          ⇄
        </button>
        <LangSelect
          label="Output Language"
          value={toLang}
          onChange={handleToChange}
        />
      </div>

      {/* STATUS ROW */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          flexShrink: 0,
        }}
      >
        <StatusDot status={status} isListening={isListening} />
        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
          {showDetected && (
            <span
              style={{
                fontFamily: "var(--mono)",
                fontSize: "0.58rem",
                color: "var(--accent)",
                background: "var(--accent-dim)",
                border: "1px solid rgba(56,189,248,0.2)",
                padding: "2px 8px",
                borderRadius: "4px",
                animation: "fadeUp 0.3s ease",
              }}
            >
              detected: {detectedLang}
            </span>
          )}
          {inputMode === "text" && (
            <span
              style={{
                fontFamily: "var(--mono)",
                fontSize: "0.58rem",
                color: "var(--text-muted)",
              }}
            >
              {inputText.length} / 2000
            </span>
          )}
        </div>
      </div>

      {/* PANELS */}
      <div style={{ display: "flex", gap: "12px", flex: 1, minHeight: 0 }}>
        {/* ── INPUT PANEL ── */}
        <div
          style={{
            flex: 1,
            display: "flex",
            flexDirection: "column",
            background: "var(--surface)",
            border: "1px solid var(--border)",
            borderRadius: "14px",
            overflow: "hidden",
            minHeight: 0,
          }}
        >
          {/* panel header */}
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              padding: "10px 14px",
              borderBottom: "1px solid var(--border)",
              background: "rgba(0,0,0,0.25)",
              flexShrink: 0,
            }}
          >
            <span
              style={{
                fontFamily: "var(--mono)",
                fontSize: "0.58rem",
                letterSpacing: "0.2em",
                textTransform: "uppercase",
                color: "var(--text-muted)",
              }}
            >
              Source
            </span>
            <div style={{ display: "flex", gap: "6px", alignItems: "center" }}>
              {/* mode toggle */}
              <div
                style={{
                  display: "flex",
                  background: "var(--surface3)",
                  border: "1px solid var(--border)",
                  borderRadius: "6px",
                  padding: "2px",
                  gap: "2px",
                }}
              >
                {["text", "voice"].map((m) => (
                  <button
                    key={m}
                    onClick={() => handleModeChange(m)}
                    style={{
                      padding: "3px 11px",
                      borderRadius: "4px",
                      border: "none",
                      background:
                        inputMode === m ? "var(--accent)" : "transparent",
                      color: inputMode === m ? "#000" : "var(--text-muted)",
                      fontFamily: "var(--mono)",
                      fontSize: "0.6rem",
                      fontWeight: 600,
                      cursor: "pointer",
                      transition: "all 0.15s",
                      letterSpacing: "0.06em",
                      textTransform: "uppercase",
                    }}
                  >
                    {m === "text" ? "⌨ Text" : "🎤 Voice"}
                  </button>
                ))}
              </div>
              {(inputText || isListening) && (
                <Btn onClick={handleClear} color="var(--red)" title="Clear">
                  ✕
                </Btn>
              )}
            </div>
          </div>

          {/* panel body */}
          {inputMode === "text" ? (
            <textarea
              value={inputText}
              onChange={(e) => handleTextChange(e.target.value)}
              maxLength={2000}
              placeholder="Type text to translate…"
              style={{
                flex: 1,
                background: "transparent",
                border: "none",
                outline: "none",
                resize: "none",
                color: "var(--text)",
                fontSize: "1rem",
                lineHeight: 1.8,
                padding: "16px 18px",
                caretColor: "var(--accent)",
              }}
            />
          ) : (
            <div
              style={{
                flex: 1,
                display: "flex",
                flexDirection: "column",
                padding: "16px 18px",
                gap: "14px",
                minHeight: 0,
              }}
            >
              {/* big voice button */}
              <button
                onClick={toggleVoice}
                disabled={!voiceSupported}
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  gap: "12px",
                  padding: "14px 24px",
                  borderRadius: "10px",
                  border: `1.5px solid ${
                    isListening ? "var(--pink)" : "var(--border2)"
                  }`,
                  background: isListening
                    ? "var(--pink-dim)"
                    : "var(--surface2)",
                  color: isListening ? "var(--pink)" : "var(--text-soft)",
                  fontSize: "0.8rem",
                  fontFamily: "var(--mono)",
                  fontWeight: 500,
                  letterSpacing: "0.08em",
                  cursor: voiceSupported ? "pointer" : "not-allowed",
                  transition: "all 0.2s",
                  userSelect: "none",
                  position: "relative",
                  overflow: "hidden",
                }}
              >
                {/* ripple ring */}
                {isListening && (
                  <span
                    style={{
                      position: "absolute",
                      inset: 0,
                      borderRadius: "inherit",
                      border: "1px solid var(--pink)",
                      animation: "rippleOut 1.4s infinite",
                      opacity: 0,
                    }}
                  />
                )}
                <VoiceWave active={isListening} volume={volume} />
                <span style={{ position: "relative" }}>
                  {isListening ? "■  STOP RECORDING" : "●  START RECORDING"}
                </span>
              </button>

              {!voiceSupported && (
                <p
                  style={{
                    fontFamily: "var(--mono)",
                    fontSize: "0.68rem",
                    color: "var(--red)",
                    textAlign: "center",
                  }}
                >
                  Voice not supported in this browser. Use Chrome or Edge.
                </p>
              )}

              {/* transcript box */}
              <div
                style={{
                  flex: 1,
                  overflowY: "auto",
                  minHeight: 0,
                  background: "var(--surface2)",
                  border: `1px solid ${
                    isListening ? "rgba(244,114,182,0.2)" : "var(--border)"
                  }`,
                  borderRadius: "8px",
                  padding: "12px 14px",
                  transition: "border-color 0.3s",
                }}
              >
                {!inputText && !interim && !isListening && (
                  <p
                    style={{
                      color: "var(--text-muted)",
                      fontStyle: "italic",
                      fontSize: "0.9rem",
                    }}
                  >
                    Speak — transcript appears here…
                  </p>
                )}
                {inputText && (
                  <p
                    style={{
                      fontSize: "0.97rem",
                      lineHeight: 1.8,
                      color: "var(--text)",
                      whiteSpace: "pre-wrap",
                      wordBreak: "break-word",
                    }}
                  >
                    {inputText}
                  </p>
                )}
                {interim && (
                  <p
                    style={{
                      fontSize: "0.97rem",
                      lineHeight: 1.8,
                      color: "var(--text-soft)",
                      fontStyle: "italic",
                    }}
                  >
                    {interim}
                    <span
                      style={{
                        display: "inline-block",
                        width: 2,
                        height: "1em",
                        background: "var(--pink)",
                        marginLeft: 3,
                        verticalAlign: "text-bottom",
                        animation: "blink 0.6s infinite",
                      }}
                    />
                  </p>
                )}
                {isListening && !inputText && !interim && (
                  <p
                    style={{
                      color: "var(--pink)",
                      fontSize: "0.88rem",
                      fontStyle: "italic",
                    }}
                  >
                    Listening…
                  </p>
                )}
              </div>
            </div>
          )}
        </div>

        {/* ── OUTPUT PANEL ── */}
        <div
          style={{
            flex: 1,
            display: "flex",
            flexDirection: "column",
            background: "var(--surface)",
            border: "1px solid var(--border)",
            borderLeft: "2px solid rgba(56,189,248,0.15)",
            borderRadius: "14px",
            overflow: "hidden",
            minHeight: 0,
          }}
        >
          {/* panel header */}
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              padding: "10px 14px",
              borderBottom: "1px solid var(--border)",
              background: "rgba(0,0,0,0.25)",
              flexShrink: 0,
            }}
          >
            <span
              style={{
                fontFamily: "var(--mono)",
                fontSize: "0.58rem",
                letterSpacing: "0.2em",
                textTransform: "uppercase",
                color: "var(--text-muted)",
              }}
            >
              Translation
            </span>
            <div style={{ display: "flex", gap: "6px", alignItems: "center" }}>
              {/* output mode toggle */}
              <div
                style={{
                  display: "flex",
                  background: "var(--surface3)",
                  border: "1px solid var(--border)",
                  borderRadius: "6px",
                  padding: "2px",
                  gap: "2px",
                }}
              >
                {["text", "voice"].map((m) => (
                  <button
                    key={m}
                    onClick={() => setOutputMode(m)}
                    style={{
                      padding: "3px 11px",
                      borderRadius: "4px",
                      border: "none",
                      background:
                        outputMode === m ? "var(--green)" : "transparent",
                      color: outputMode === m ? "#000" : "var(--text-muted)",
                      fontFamily: "var(--mono)",
                      fontSize: "0.6rem",
                      fontWeight: 600,
                      cursor: "pointer",
                      transition: "all 0.15s",
                      letterSpacing: "0.06em",
                      textTransform: "uppercase",
                    }}
                  >
                    {m === "text" ? "📄 Text" : "🔊 Voice"}
                  </button>
                ))}
              </div>
              {translation && (
                <>
                  <Btn
                    onClick={handleCopy}
                    active={copied}
                    color="var(--green)"
                    title="Copy"
                  >
                    {copied ? "✓ copied" : "⎘ copy"}
                  </Btn>
                  {outputMode === "voice" && (
                    <Btn
                      onClick={
                        speaking ? stopTTS : () => speak(translation, toLang)
                      }
                      active={speaking}
                      color="var(--accent)"
                      title={speaking ? "Stop" : "Speak"}
                    >
                      {speaking ? "■ stop" : "♪ speak"}
                    </Btn>
                  )}
                </>
              )}
            </div>
          </div>

          {/* output body */}
          <div
            style={{
              flex: 1,
              overflowY: "auto",
              padding: "16px 18px",
              minHeight: 0,
            }}
          >
            {status === "loading" && !translation && <Skeleton />}
            {!translation && status !== "loading" && (
              <p
                style={{
                  color: "var(--text-muted)",
                  fontStyle: "italic",
                  fontSize: "0.95rem",
                  lineHeight: 1.8,
                }}
              >
                Translation will appear here…
              </p>
            )}
            {error && (
              <div
                style={{
                  background: "rgba(248,113,113,0.08)",
                  border: "1px solid rgba(248,113,113,0.2)",
                  borderRadius: "8px",
                  padding: "12px 14px",
                }}
              >
                <p
                  style={{
                    color: "var(--red)",
                    fontFamily: "var(--mono)",
                    fontSize: "0.75rem",
                  }}
                >
                  ⚠ {error}
                </p>
                <p
                  style={{
                    color: "var(--text-soft)",
                    fontSize: "0.8rem",
                    marginTop: 6,
                  }}
                >
                  Make sure the ML server is running on port 8000.
                </p>
              </div>
            )}
            {translation && (
              <p
                style={{
                  fontSize: "1rem",
                  lineHeight: 1.85,
                  color: "var(--text)",
                  whiteSpace: "pre-wrap",
                  wordBreak: "break-word",
                  animation: "fadeUp 0.25s ease",
                }}
              >
                {translation}
                {status === "streaming" && (
                  <span
                    style={{
                      display: "inline-block",
                      width: 2,
                      height: "1.1em",
                      background: "var(--accent)",
                      marginLeft: 3,
                      verticalAlign: "text-bottom",
                      animation: "blink 0.55s infinite",
                    }}
                  />
                )}
              </p>
            )}

            {/* speaking waveform when output mode is voice + speaking */}
            {outputMode === "voice" && speaking && (
              <div
                style={{
                  marginTop: 16,
                  display: "flex",
                  alignItems: "center",
                  gap: "8px",
                }}
              >
                <VoiceWave active volume={60} />
                <span
                  style={{
                    fontFamily: "var(--mono)",
                    fontSize: "0.62rem",
                    color: "var(--accent)",
                  }}
                >
                  speaking…
                </span>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* FOOTER */}
      {/* <footer
        style={{
          flexShrink: 0,
          textAlign: "center",
          fontFamily: "var(--mono)",
          fontSize: "0.56rem",
          color: "var(--text-dim)",
          letterSpacing: "0.07em",
        }}
      >
        Powered by{" "}
        <span style={{ color: "var(--accent)" }}>Helsinki-NLP MarianMT</span>
        {" · "}
        <span style={{ color: "var(--green)" }}>PyTorch + FastAPI</span>
        {" · "}
        Web Speech API · 100% local · no API key
      </footer> */}
    </div>
  );
}
