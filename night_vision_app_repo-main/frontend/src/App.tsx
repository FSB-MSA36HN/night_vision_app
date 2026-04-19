import { FormEvent, ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { JobResponse } from "./types";

const ACTIVE_POLL_MS = 3000;
const IDLE_POLL_MS = 12000;
const LIVE_WIDTH = 640;
const LIVE_HEIGHT = 360;
const LIVE_TARGET_FPS = 15;
const WS_PATH = "/api/stream/ws";
const DEV_FRONTEND_PORT = "5173";
const DEV_BACKEND_PORT = "8000";

type AppMode = "video" | "batch";
type StreamState = "idle" | "connecting" | "live" | "error";
type StreamSource = "video-file" | null;

type VideoFrameCallback = (now: number, metadata: unknown) => void;
type VideoFrameCapableElement = HTMLVideoElement & {
  requestVideoFrameCallback?: (callback: VideoFrameCallback) => number;
  cancelVideoFrameCallback?: (handle: number) => void;
};

function App() {
  const [mode, setMode] = useState<AppMode>("video");
  const [jobs, setJobs] = useState<JobResponse[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [batchFile, setBatchFile] = useState<File | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [batchPreviewUrl, setBatchPreviewUrl] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [streamState, setStreamState] = useState<StreamState>("idle");
  const [streamError, setStreamError] = useState<string | null>(null);
  const [processedFrameUrl, setProcessedFrameUrl] = useState<string | null>(null);
  const [streamStats, setStreamStats] = useState({ fps: 0, latencyMs: 0 });
  const [uploadRealtimeActive, setUploadRealtimeActive] = useState(false);

  const uploadVideoRef = useRef<HTMLVideoElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const socketRef = useRef<WebSocket | null>(null);
  const sendLoopRef = useRef<number | null>(null);
  const uploadFrameCallbackRef = useRef<number | null>(null);
  const streamSourceRef = useRef<StreamSource>(null);
  const inFlightRef = useRef(false);
  const lastFrameSentAtRef = useRef(0);
  const lastFrameReceivedAtRef = useRef(0);
  const sendTimestampRef = useRef(0);
  const processedFrameUrlRef = useRef<string | null>(null);

  const selectedJob = useMemo(
    () => jobs.find((job) => job.id === selectedJobId) ?? null,
    [jobs, selectedJobId],
  );
  const hasActiveJobs = useMemo(
    () => jobs.some((job) => job.status === "queued" || job.status === "running"),
    [jobs],
  );

  useEffect(() => {
    let cancelled = false;

    const fetchJobs = async () => {
      const response = await fetch("/api/jobs");
      if (!response.ok) {
        throw new Error("Could not load jobs.");
      }
      const payload = (await response.json()) as { jobs: JobResponse[] };
      if (cancelled) return;
      setJobs(payload.jobs);
      setSelectedJobId((current) => current ?? payload.jobs[0]?.id ?? null);
    };

    fetchJobs().catch((reason: unknown) => setMessage(reason instanceof Error ? reason.message : "Unknown error"));
    const intervalId = window.setInterval(() => {
      fetchJobs().catch((reason: unknown) => setMessage(reason instanceof Error ? reason.message : "Unknown error"));
    }, hasActiveJobs ? ACTIVE_POLL_MS : IDLE_POLL_MS);

    return () => {
      cancelled = true;
      window.clearInterval(intervalId);
    };
  }, [hasActiveJobs]);

  useEffect(() => {
    if (!videoFile) {
      setVideoUrl((current) => {
        if (current) URL.revokeObjectURL(current);
        return null;
      });
      stopVideoRealtime();
      return;
    }

    const nextUrl = URL.createObjectURL(videoFile);
    setVideoUrl((current) => {
      if (current) URL.revokeObjectURL(current);
      return nextUrl;
    });

    return () => URL.revokeObjectURL(nextUrl);
  }, [videoFile]);

  useEffect(() => {
    if (!batchFile) {
      setBatchPreviewUrl((current) => {
        if (current) URL.revokeObjectURL(current);
        return null;
      });
      return;
    }

    const nextUrl = URL.createObjectURL(batchFile);
    setBatchPreviewUrl((current) => {
      if (current) URL.revokeObjectURL(current);
      return nextUrl;
    });

    return () => URL.revokeObjectURL(nextUrl);
  }, [batchFile]);

  useEffect(() => {
    return () => {
      stopStream();
      revokeProcessedFrame();
    };
  }, []);

  const revokeProcessedFrame = () => {
    const current = processedFrameUrlRef.current;
    if (current) {
      URL.revokeObjectURL(current);
      processedFrameUrlRef.current = null;
    }
  };

  const clearProcessedFrame = () => {
    revokeProcessedFrame();
    setProcessedFrameUrl(null);
    setStreamStats({ fps: 0, latencyMs: 0 });
  };

  const updateProcessedFrame = (blob: Blob) => {
    const nextUrl = URL.createObjectURL(blob);
    setProcessedFrameUrl((current) => {
      if (current) URL.revokeObjectURL(current);
      processedFrameUrlRef.current = nextUrl;
      return nextUrl;
    });
  };

  const cancelUploadFrameLoop = () => {
    const video = uploadVideoRef.current as VideoFrameCapableElement | null;
    if (uploadFrameCallbackRef.current === null) return;
    if (video?.cancelVideoFrameCallback) {
      video.cancelVideoFrameCallback(uploadFrameCallbackRef.current);
    } else {
      window.clearTimeout(uploadFrameCallbackRef.current);
    }
    uploadFrameCallbackRef.current = null;
  };

  const stopStream = () => {
    if (sendLoopRef.current !== null) {
      window.clearInterval(sendLoopRef.current);
      sendLoopRef.current = null;
    }
    cancelUploadFrameLoop();
    inFlightRef.current = false;

    const socket = socketRef.current;
    socketRef.current = null;
    if (socket && socket.readyState === WebSocket.OPEN) {
      socket.close(1000, "stream stopped");
    }

    streamSourceRef.current = null;
    setStreamState("idle");
  };

  const openStreamSocket = (source: Exclude<StreamSource, null>) => {
    stopStream();
    clearProcessedFrame();
    setStreamError(null);
    setStreamState("connecting");
    streamSourceRef.current = source;

    const socket = new WebSocket(buildWebSocketUrl());
    socket.binaryType = "blob";
    socketRef.current = socket;

    socket.onopen = () => {
      setStreamState("live");
      queueUploadVideoFrame();
    };

    socket.onmessage = (event) => {
      if (!(event.data instanceof Blob)) return;
      const now = performance.now();
      inFlightRef.current = false;
      const latencyMs = sendTimestampRef.current > 0 ? now - sendTimestampRef.current : 0;
      const fps = lastFrameReceivedAtRef.current > 0 ? 1000 / Math.max(now - lastFrameReceivedAtRef.current, 1) : 0;
      lastFrameReceivedAtRef.current = now;
      setStreamStats({ fps, latencyMs });
      updateProcessedFrame(event.data);
    };

    socket.onerror = () => {
      setStreamError("WebSocket stream failed. Check if backend is running on port 8000.");
      setStreamState("error");
    };

    socket.onclose = () => {
      if (sendLoopRef.current !== null) {
        window.clearInterval(sendLoopRef.current);
        sendLoopRef.current = null;
      }
      cancelUploadFrameLoop();
      inFlightRef.current = false;
      if (streamSourceRef.current === source) {
        streamSourceRef.current = null;
        setStreamState("idle");
      }
    };
  };

  const pushFrame = async (video: HTMLVideoElement | null) => {
    const socket = socketRef.current;
    const canvas = captureCanvasRef.current;
    if (!socket || socket.readyState !== WebSocket.OPEN || !video || !canvas || inFlightRef.current) return;
    if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return;

    const now = performance.now();
    if (now - lastFrameSentAtRef.current < 1000 / LIVE_TARGET_FPS) return;

    const captureSize = getContainedFrameSize(video.videoWidth, video.videoHeight, LIVE_WIDTH, LIVE_HEIGHT);
    canvas.width = captureSize.width;
    canvas.height = captureSize.height;
    const context = canvas.getContext("2d", { alpha: false, desynchronized: true });
    if (!context) return;

    context.drawImage(video, 0, 0, captureSize.width, captureSize.height);
    const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.72));
    if (!blob) return;

    inFlightRef.current = true;
    lastFrameSentAtRef.current = now;
    sendTimestampRef.current = now;
    socket.send(blob);
  };

  const queueUploadVideoFrame = () => {
    const video = uploadVideoRef.current as VideoFrameCapableElement | null;
    if (!video || video.paused || video.ended || streamSourceRef.current !== "video-file") return;

    if (video.requestVideoFrameCallback) {
      uploadFrameCallbackRef.current = video.requestVideoFrameCallback(() => {
        void pushFrame(video).finally(queueUploadVideoFrame);
      });
      return;
    }

    uploadFrameCallbackRef.current = window.setTimeout(() => {
      void pushFrame(video).finally(queueUploadVideoFrame);
    }, Math.round(1000 / LIVE_TARGET_FPS));
  };

  const startVideoRealtime = async () => {
    const video = uploadVideoRef.current;
    if (!video) {
      setStreamError("Choose a video file first.");
      return;
    }

    setUploadRealtimeActive(true);
    setStreamError(null);
    openStreamSocket("video-file");
    if (video.paused) {
      await video.play();
    } else {
      queueUploadVideoFrame();
    }
  };

  const stopVideoRealtime = () => {
    if (streamSourceRef.current === "video-file") stopStream();
    setUploadRealtimeActive(false);
    clearProcessedFrame();
  };

  const submitBatchJob = async (event: FormEvent) => {
    event.preventDefault();
    if (!batchFile) {
      setMessage("Choose an image first.");
      return;
    }

    setSubmitting(true);
    setMessage(null);
    try {
      const form = new FormData();
      form.append("file", batchFile);
      const response = await fetch("/api/jobs", { method: "POST", body: form });
      if (!response.ok) {
        const payload = (await response.json()) as { detail?: string };
        throw new Error(payload.detail ?? "Upload failed.");
      }
      const payload = (await response.json()) as { job: JobResponse };
      setJobs((current) => [payload.job, ...current]);
      setSelectedJobId(payload.job.id);
      setBatchFile(null);
    } catch (reason) {
      setMessage(reason instanceof Error ? reason.message : "Upload failed.");
    } finally {
      setSubmitting(false);
    }
  };

  const batchOriginalUrl = selectedJob?.assets.original ?? batchPreviewUrl;
  const batchProcessedUrl = selectedJob?.assets.annotated ?? null;

  return (
    <div className="page-shell">
      <header className="app-header">
        <div>
          <p className="eyebrow">Night vision vehicle safety core</p>
          <h1>Night Vision Assist</h1>
        </div>
        <nav className="mode-tabs" aria-label="App mode">
          <button className={mode === "video" ? "active" : ""} onClick={() => setMode("video")} type="button">
            Video realtime
          </button>
          <button className={mode === "batch" ? "active" : ""} onClick={() => setMode("batch")} type="button">
            Batch jobs
          </button>
        </nav>
      </header>

      {mode === "video" ? (
        <Workspace
          title="Video realtime side-by-side"
          controls={
            <>
              <label className="file-control">
                <span>Video file</span>
                <input type="file" accept="video/*" onChange={(event) => setVideoFile(event.target.files?.[0] ?? null)} />
              </label>
              <div className="button-row">
                <button onClick={() => void startVideoRealtime()} disabled={!videoUrl || uploadRealtimeActive} type="button">
                  Start realtime
                </button>
                <button className="secondary-button" onClick={stopVideoRealtime} disabled={!uploadRealtimeActive} type="button">
                  Stop
                </button>
              </div>
              <StreamStats state={uploadRealtimeActive ? streamState : "idle"} fps={streamStats.fps} latencyMs={streamStats.latencyMs} />
              {streamError ? <p className="error-text">{streamError}</p> : null}
            </>
          }
        >
          <CompareGrid
            leftTitle="Original video"
            rightTitle="Enhanced + detect"
            left={
              videoUrl ? (
                <video
                  ref={uploadVideoRef}
                  controls
                  playsInline
                  src={videoUrl}
                  onPlay={() => {
                    if (uploadRealtimeActive && streamSourceRef.current !== "video-file") openStreamSocket("video-file");
                    if (uploadRealtimeActive) queueUploadVideoFrame();
                  }}
                  onPause={cancelUploadFrameLoop}
                  onEnded={cancelUploadFrameLoop}
                  onSeeked={() => {
                    if (uploadRealtimeActive) void pushFrame(uploadVideoRef.current);
                  }}
                />
              ) : (
                <p className="empty-state">Choose a video file to start.</p>
              )
            }
            right={
              processedFrameUrl ? (
                <img src={processedFrameUrl} alt="Processed realtime video" />
              ) : (
                <p className="empty-state">Processed output will appear here.</p>
              )
            }
          />
        </Workspace>
      ) : null}

      {mode === "batch" ? (
        <Workspace
          title="Batch image processing"
          controls={
            <form className="control-stack" onSubmit={submitBatchJob}>
              <label className="file-control">
                <span>Image file</span>
                <input type="file" accept="image/*" onChange={(event) => setBatchFile(event.target.files?.[0] ?? null)} />
              </label>
              <button type="submit" disabled={submitting}>
                {submitting ? "Uploading..." : "Queue image job"}
              </button>
              {message ? <p className="error-text">{message}</p> : null}
            </form>
          }
        >
          <CompareGrid
            leftTitle="Original"
            rightTitle="Processed"
            left={<BatchMedia url={batchOriginalUrl} />}
            right={<BatchMedia url={batchProcessedUrl} />}
          />
          <JobStrip jobs={jobs} selectedJobId={selectedJobId} onSelect={setSelectedJobId} />
        </Workspace>
      ) : null}

      <canvas ref={captureCanvasRef} className="hidden-canvas" />
    </div>
  );
}

function Workspace({ title, controls, children }: { title: string; controls: ReactNode; children: ReactNode }) {
  return (
    <main className="workspace">
      <section className="control-panel">
        <h2>{title}</h2>
        <div className="control-stack">{controls}</div>
      </section>
      <section className="stage-panel">{children}</section>
    </main>
  );
}

function CompareGrid({ leftTitle, rightTitle, left, right }: { leftTitle: string; rightTitle: string; left: ReactNode; right: ReactNode }) {
  return (
    <div className="compare-grid">
      <Frame title={leftTitle}>{left}</Frame>
      <Frame title={rightTitle}>{right}</Frame>
    </div>
  );
}

function Frame({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="media-frame">
      <div className="frame-title">{title}</div>
      <div className="media-surface">{children}</div>
    </div>
  );
}

function StreamStats({ state, fps, latencyMs }: { state: StreamState; fps: number; latencyMs: number }) {
  return (
    <div className="stats-grid">
      <div>
        <span>Status</span>
        <strong>{state}</strong>
      </div>
      <div>
        <span>FPS</span>
        <strong>{fps.toFixed(1)}</strong>
      </div>
      <div>
        <span>Latency</span>
        <strong>{Math.round(latencyMs)} ms</strong>
      </div>
    </div>
  );
}

function BatchMedia({ url }: { url: string | null }) {
  if (!url) return <p className="empty-state">Asset not ready.</p>;
  return <img src={url} alt="Batch asset" />;
}

function JobStrip({
  jobs,
  selectedJobId,
  onSelect,
}: {
  jobs: JobResponse[];
  selectedJobId: string | null;
  onSelect: (jobId: string) => void;
}) {
  if (jobs.length === 0) {
    return <p className="empty-state compact">No batch jobs yet.</p>;
  }
  return (
    <div className="job-strip">
      {jobs.slice(0, 8).map((job) => (
        <button key={job.id} className={job.id === selectedJobId ? "active" : ""} type="button" onClick={() => onSelect(job.id)}>
          <span>{job.filename}</span>
          <strong>{job.status}</strong>
        </button>
      ))}
    </div>
  );
}

function buildWebSocketUrl(): string {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const { hostname, port } = window.location;
  const targetPort = port === DEV_FRONTEND_PORT ? DEV_BACKEND_PORT : port;
  const host = targetPort ? `${hostname}:${targetPort}` : hostname;
  return `${protocol}//${host}${WS_PATH}`;
}

function getContainedFrameSize(width: number, height: number, maxWidth: number, maxHeight: number) {
  if (width <= 0 || height <= 0) {
    return { width: maxWidth, height: maxHeight };
  }

  const scale = Math.min(maxWidth / width, maxHeight / height, 1);
  return {
    width: Math.max(1, Math.round(width * scale)),
    height: Math.max(1, Math.round(height * scale)),
  };
}

export default App;
