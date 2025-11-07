import React, { useState, useRef, useEffect } from 'react';
import { ParakeetModel, getParakeetModel } from 'parakeet.js';
import './App.css';

const SAMPLE_RATE = 16000;
const AUDIO_CHUNK_DURATION = 3; // seconds - process every 3 seconds of audio
const BUFFER_SIZE = 4096;

// VAD parameters
const VAD_CONFIG = {
  threshold: 0.015, // RMS threshold for voice detection
  silenceFrames: 30, // Frames of silence before stopping
  minSpeechDuration: 0.2,
  minSilenceDuration: 0.5
};

export default function App() {
  const repoId = 'istupakov/parakeet-tdt-0.6b-v2-onnx';
  const [backend, setBackend] = useState('webgpu-hybrid');
  const [encoderQuant, setEncoderQuant] = useState('fp32');
  const [decoderQuant, setDecoderQuant] = useState('int8');
  const [preprocessor, setPreprocessor] = useState('nemo128');
  const [status, setStatus] = useState('Idle');
  const [progress, setProgress] = useState('');
  const [progressText, setProgressText] = useState('');
  const [progressPct, setProgressPct] = useState(null);
  const [text, setText] = useState('');
  const [latestMetrics, setLatestMetrics] = useState(null);
  const [transcriptions, setTranscriptions] = useState([]);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [verboseLog, setVerboseLog] = useState(false);
  const [frameStride, setFrameStride] = useState(1);
  const [dumpDetail, setDumpDetail] = useState(false);
  const maxCores = navigator.hardwareConcurrency || 8;
  const [cpuThreads, setCpuThreads] = useState(Math.max(1, maxCores - 2));
  const modelRef = useRef(null);
  const fileInputRef = useRef(null);

  // Microphone recording state
  const [isRecording, setIsRecording] = useState(false);
  const audioContextRef = useRef(null);
  const audioProcessorRef = useRef(null);
  const audioBufferRef = useRef([]);
  const voiceActiveFrameCountRef = useRef(0);
  const silenceFrameCountRef = useRef(0);
  const micStreamRef = useRef(null);
  const analyserRef = useRef(null);
  const canvasRef = useRef(null);
  const animationIdRef = useRef(null);

  // Auto-adjust quant presets when backend changes
  useEffect(() => {
    if (backend.startsWith('webgpu')) {
      setEncoderQuant('fp32');
      setDecoderQuant('int8');
    } else {
      setEncoderQuant('int8');
      setDecoderQuant('int8');
    }
  }, [backend]);

  async function loadModel() {
    setStatus('Loading model…');
    setProgress('');
    setProgressText('');
    setProgressPct(0);
    console.time('LoadModel');

    try {
      const progressCallback = ({ loaded, total, file }) => {
        const pct = total > 0 ? Math.round((loaded / total) * 100) : 0;
        setProgressText(`${file}: ${pct}%`);
        setProgressPct(pct);
      };

      // 1. Download all model files from HuggingFace Hub
      const modelUrls = await getParakeetModel(repoId, { 
        encoderQuant,
        decoderQuant,
        preprocessor,
        backend,
        progress: progressCallback 
      });

      // Show compiling sessions stage
      setStatus('Creating sessions…');
      setProgressText('Compiling model (this may take ~10 s)…');
      setProgressPct(null);

      // 2. Create the model instance with all file URLs
      modelRef.current = await ParakeetModel.fromUrls({ 
        ...modelUrls.urls,
        filenames: modelUrls.filenames,
        backend, 
        verbose: verboseLog,
        cpuThreads,
      });

      // 3. Warm-up and verify
      setStatus('Warming up & verifying…');
      setProgressText('Running a test transcription…');
      const expectedText = 'it is not life as we know or understand it';
      
      try {
        const audioRes = await fetch('/assets/life_Jim.wav');
        const buf = await audioRes.arrayBuffer();
        const audioCtx = new AudioContext({ sampleRate: 16000 });
        const decoded = await audioCtx.decodeAudioData(buf);
        const pcm = decoded.getChannelData(0);
        
        const { utterance_text } = await modelRef.current.transcribe(pcm, 16000);

        // Normalize both texts: lowercase and remove punctuation
        const normalize = (str) => str.toLowerCase().replace(/[.,\/#!$%\^&\*;:{}=\-_`~()]/g,"");

        if (normalize(utterance_text).includes(normalize(expectedText))) {
          console.log('[App] Model verification successful.');
          setStatus('Model ready ✔');
        } else {
          console.error(`[App] Model verification failed! Expected: "${expectedText}", Got: "${utterance_text}"`);
          setStatus('Model verification failed!');
        }
      } catch (err) {
        console.error('[App] Warm-up transcription failed', err);
        setStatus('Warm-up failed!');
      }

      console.timeEnd('LoadModel');
      // setStatus('Model ready ✔'); // Status is now set by verification
      setProgressText('');
      setProgressPct(null);
    } catch (e) {
      console.error(e);
      setStatus(`Failed: ${e.message}`);
      setProgress('');
    }
  }

  async function transcribeFile(e) {
    if (!modelRef.current) return alert('Load model first');
    const file = e.target.files?.[0];
    if (!file) return;

    setIsTranscribing(true);
    setStatus(`Transcribing "${file.name}"…`);

    try {
      const buf = await file.arrayBuffer();
      const audioCtx = new AudioContext({ sampleRate: 16000 });
      const decoded = await audioCtx.decodeAudioData(buf);
      const pcm = decoded.getChannelData(0);

      console.time(`Transcribe-${file.name}`);
      const res = await modelRef.current.transcribe(pcm, 16_000, { 
        returnTimestamps: true, 
        returnConfidences: true , frameStride
      });
      console.timeEnd(`Transcribe-${file.name}`);

      if (dumpDetail) {
        console.log('[Parakeet] Detailed transcription output', res);
      }
      setLatestMetrics(res.metrics);
      // Add to transcriptions list
      const newTranscription = {
        id: Date.now(),
        filename: file.name,
        text: res.utterance_text,
        timestamp: new Date().toLocaleTimeString(),
        duration: pcm.length / 16000, // duration in seconds
        wordCount: res.words?.length || 0,
        confidence: res.confidence_scores?.token_avg ?? res.confidence_scores?.word_avg ?? null,
        metrics: res.metrics
      };

      setTranscriptions(prev => [newTranscription, ...prev]);
      setText(res.utterance_text); // Show latest transcription
      setStatus('Model ready ✔'); // Ready for next file
      
    } catch (error) {
      console.error('Transcription failed:', error);
      setStatus('Transcription failed');
      alert(`Failed to transcribe "${file.name}": ${error.message}`);
    } finally {
      setIsTranscribing(false);
      // Clear the file input so the same file can be selected again
      if (fileInputRef.current) {
        fileInputRef.current.value = '';
      }
    }
  }

  function clearTranscriptions() {
    setTranscriptions([]);
    setText('');
  }

  // Utility functions
  function appendFloat32ToArray(buffer, inputData) {
    buffer.push(...inputData);
  }

  function convertFloat32ToInt16(float32Array) {
    const int16Array = new Int16Array(float32Array.length);
    for (let i = 0; i < float32Array.length; i++) {
      const s = Math.max(-1, Math.min(1, float32Array[i]));
      int16Array[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return int16Array;
  }

  // Start microphone recording with VAD
  async function startMicrophoneRecording() {
    console.log("start microphone recording");
    console.log(modelRef.current);
    if (!modelRef.current) {
      alert('Load model first');
      return;
    }

    try {
      setStatus('Starting microphone...');

      // Request microphone access
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          sampleRate: SAMPLE_RATE,
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          googEchoCancellation: true,
          googAutoGainControl: true,
          googNoiseSuppression: true,
          googHighpassFilter: true,
          googAudioMirroring: false
        },
        video: false
      });

      micStreamRef.current = stream;

      // Create audio context
      audioContextRef.current = new AudioContext({ sampleRate: SAMPLE_RATE });
      const source = audioContextRef.current.createMediaStreamSource(stream);

      // Create analyser for visualization
      analyserRef.current = audioContextRef.current.createAnalyser();
      analyserRef.current.fftSize = 2048;
      source.connect(analyserRef.current);

      // Start visualization
      visualizeAudio();

      // Create script processor for audio processing
      const processor = audioContextRef.current.createScriptProcessor(BUFFER_SIZE, 1, 1);
      audioProcessorRef.current = processor;

      source.connect(processor);

      // Reset buffers
      audioBufferRef.current = [];
      voiceActiveFrameCountRef.current = 0;
      silenceFrameCountRef.current = 0;

      const samplesPerChunk = SAMPLE_RATE * AUDIO_CHUNK_DURATION;

      // Process audio with VAD
      processor.onaudioprocess = async (e) => {
        try {
          const inputData = e.inputBuffer.getChannelData(0);

          // Calculate RMS for VAD
          const rms = Math.sqrt(
            inputData.reduce((sum, sample) => sum + sample * sample, 0) / inputData.length
          );
          const isVoice = rms > VAD_CONFIG.threshold;

          if (isVoice) {
            voiceActiveFrameCountRef.current++;
            silenceFrameCountRef.current = 0;
          } else {
            silenceFrameCountRef.current++;
            if (silenceFrameCountRef.current > VAD_CONFIG.silenceFrames) {
              voiceActiveFrameCountRef.current = 0;
            }
          }

          // Only buffer audio when voice is detected
          if (voiceActiveFrameCountRef.current >= 3) {
            appendFloat32ToArray(audioBufferRef.current, inputData);
            console.log(
              'Voice detected, buffer size:',
              audioBufferRef.current.length,
              'RMS:',
              rms.toFixed(4)
            );

            // Process chunks when buffer is large enough
            while (audioBufferRef.current.length >= samplesPerChunk) {
              const chunk = audioBufferRef.current.splice(0, samplesPerChunk);
              await processAudioChunk(new Float32Array(chunk));
            }
          }
        } catch (error) {
          console.error('Error in audio processing:', error);
        }
      };

      // Connect processor to destination (silent)
      const silentGain = audioContextRef.current.createGain();
      silentGain.gain.value = 0;
      processor.connect(silentGain);
      silentGain.connect(audioContextRef.current.destination);

      setIsRecording(true);
      setStatus('Recording... (speak into microphone)');
    } catch (error) {
      console.error('Error starting microphone:', error);
      setStatus('Failed to access microphone');
      alert('Error accessing microphone: ' + error.message);
    }
  }

  // Stop microphone recording
  function stopMicrophoneRecording() {
    if (audioProcessorRef.current) {
      audioProcessorRef.current.disconnect();
      audioProcessorRef.current = null;
    }

    if (audioContextRef.current) {
      audioContextRef.current.close();
      audioContextRef.current = null;
    }

    if (micStreamRef.current) {
      micStreamRef.current.getTracks().forEach((track) => track.stop());
      micStreamRef.current = null;
    }

    if (animationIdRef.current) {
      cancelAnimationFrame(animationIdRef.current);
      animationIdRef.current = null;
    }

    setIsRecording(false);
    setStatus('Model ready ✔');
    audioBufferRef.current = [];
  }

  // Process audio chunk with Parakeet
  async function processAudioChunk(pcmData) {
    if (!modelRef.current) return;

    try {
      console.log('Processing audio chunk, length:', pcmData.length / SAMPLE_RATE, 'seconds');

      const res = await modelRef.current.transcribe(pcmData, SAMPLE_RATE, {
        returnTimestamps: true,
        returnConfidences: true,
        frameStride
      });

      if (res.utterance_text && res.utterance_text.trim()) {
        console.log('Transcription:', res.utterance_text);

        const newTranscription = {
          id: Date.now(),
          filename: 'Microphone',
          text: res.utterance_text,
          timestamp: new Date().toLocaleTimeString(),
          duration: pcmData.length / SAMPLE_RATE,
          wordCount: res.words?.length || 0,
          confidence: res.confidence_scores?.token_avg ?? res.confidence_scores?.word_avg ?? null,
          metrics: res.metrics
        };

        setTranscriptions((prev) => [newTranscription, ...prev]);
        setText(res.utterance_text);
        setLatestMetrics(res.metrics);
      }
    } catch (error) {
      console.error('Error processing audio chunk:', error);
    }
  }

  // Visualize audio waveform
  function visualizeAudio() {
    const canvas = canvasRef.current;
    if (!canvas || !analyserRef.current) return;

    const canvasCtx = canvas.getContext('2d');
    const bufferLength = analyserRef.current.frequencyBinCount;
    const dataArray = new Uint8Array(bufferLength);

    const draw = () => {
      animationIdRef.current = requestAnimationFrame(draw);

      analyserRef.current.getByteTimeDomainData(dataArray);

      canvasCtx.fillStyle = 'rgb(247, 250, 252)';
      canvasCtx.fillRect(0, 0, canvas.width, canvas.height);

      canvasCtx.lineWidth = 2;
      canvasCtx.strokeStyle = 'rgb(102, 126, 234)';
      canvasCtx.beginPath();

      const sliceWidth = (canvas.width * 1.0) / bufferLength;
      let x = 0;

      for (let i = 0; i < bufferLength; i++) {
        const v = dataArray[i] / 128.0;
        const y = (v * canvas.height) / 2;

        if (i === 0) {
          canvasCtx.moveTo(x, y);
        } else {
          canvasCtx.lineTo(x, y);
        }

        x += sliceWidth;
      }

      canvasCtx.lineTo(canvas.width, canvas.height / 2);
      canvasCtx.stroke();
    };

    draw();
  }

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      stopMicrophoneRecording();
    };
  }, []);

  return (
    <div className="app">
      <h2>Parakeet JS React Demo - Using npm package</h2>

      <div className="controls">
        <p>
          <strong>Model:</strong> {repoId}
        </p>
      </div>

      <div className="controls">
        <label>
          Backend:
          <select value={backend} onChange={e=>setBackend(e.target.value)}>
            <option value="webgpu-hybrid">WebGPU</option>
            <option value="wasm">WASM (CPU)</option>
          </select>
        </label>
        {' '}
        <label>
          Encoder Quant:
          <select value={encoderQuant} onChange={e=>setEncoderQuant(e.target.value)}>
            <option value="int8">int8 (faster)</option>
            <option value="fp32">fp32 (higher quality)</option>
          </select>
        </label>
        {' '}
        <label>
          Decoder Quant:
          <select value={decoderQuant} onChange={e=>setDecoderQuant(e.target.value)}>
            <option value="int8">int8 (faster)</option>
            <option value="fp32">fp32 (higher quality)</option>
          </select>
        </label>
        {' '}
        <label>
          Preprocessor:
          <select value={preprocessor} onChange={e=>setPreprocessor(e.target.value)}>
            <option value="nemo128">nemo128 (default)</option>
          </select>
        </label>
        {' '}
        <label>
          Stride:
          <select value={frameStride} onChange={e=>setFrameStride(Number(e.target.value))}>
            <option value={1}>1</option>
            <option value={2}>2</option>
            <option value={4}>4</option>
          </select>
        </label>
        {' '}
        <label>
          <input type="checkbox" checked={verboseLog} onChange={e => setVerboseLog(e.target.checked)} />
          Verbose Log
        </label>
        {' '}
        <label style={{fontSize:'0.9em'}}>
          <input type="checkbox" checked={dumpDetail} onChange={e=>setDumpDetail(e.target.checked)} />
          Dump result to console
        </label>
        {(backend === 'wasm' || backend.startsWith('webgpu')) && (
          <label style={{fontSize:'0.9em'}}>
            Threads:
            <input type="number" min="1" max={maxCores} value={cpuThreads} onChange={e=>setCpuThreads(Number(e.target.value))} style={{width:'4rem'}} />
          </label>
        )}
        <button 
          onClick={loadModel} 
          disabled={!status.toLowerCase().includes('fail') && status !== 'Idle'}
          className="primary"
        >
          {status === 'Model ready ✔' ? 'Model Loaded' : 'Load Model'}
        </button>
      </div>

      {typeof SharedArrayBuffer === 'undefined' && backend === 'wasm' && (
        <div style={{ 
          marginBottom: '1rem', 
          padding: '0.5rem', 
          backgroundColor: '#fff3cd', 
          border: '1px solid #ffeaa7',
          borderRadius: '4px',
          fontSize: '0.9em'
        }}>
          ⚠️ <strong>Performance Note:</strong> SharedArrayBuffer is not available. 
          WASM will run single-threaded. For better performance, serve over HTTPS 
          with proper headers or use WebGPU.
        </div>
      )}

      <div className="controls">
        <input 
          ref={fileInputRef}
          type="file" 
          accept="audio/*" 
          onChange={transcribeFile} 
          disabled={status !== 'Model ready ✔' || isTranscribing || isRecording} 
        />
        {transcriptions.length > 0 && (
          <button 
            onClick={clearTranscriptions} 
            style={{ marginLeft: '1rem', padding: '0.25rem 0.5rem' }}
          >
            Clear History
          </button>
        )}
      </div>

      {/* Microphone Recording Controls */}
      <div className="controls" style={{ marginTop: '1rem', padding: '1rem', backgroundColor: '#f0f7ff', borderRadius: '8px' }}>
        <h3 style={{ marginTop: 0 }}>🎤 Microphone Recording</h3>
        <div style={{ display: 'flex', gap: '1rem', alignItems: 'center', marginBottom: '1rem' }}>
          <button 
            onClick={startMicrophoneRecording}
            disabled={status !== 'Model ready ✔' || isRecording}
            className="primary"
            style={{ backgroundColor: '#48bb78' }}
          >
            🎤 Start Recording
          </button>
          <button 
            onClick={stopMicrophoneRecording}
            disabled={!isRecording}
            style={{ backgroundColor: '#f56565', color: 'white' }}
          >
            ⏹️ Stop Recording
          </button>
          {isRecording && (
            <span style={{ color: '#f56565', fontWeight: 'bold', animation: 'pulse 1.5s ease-in-out infinite' }}>
              ● Recording...
            </span>
          )}
        </div>
        {isRecording && (
          <div style={{ marginTop: '1rem' }}>
            <canvas 
              ref={canvasRef} 
              width="800" 
              height="100" 
              style={{ 
                width: '100%', 
                maxWidth: '800px', 
                height: '100px', 
                backgroundColor: '#f7fafc', 
                borderRadius: '8px',
                border: '1px solid #e2e8f0'
              }}
            />
          </div>
        )}
        <p style={{ fontSize: '0.9em', color: '#666', marginBottom: 0 }}>
          Voice activity detection (VAD) enabled. Speech will be automatically transcribed in {AUDIO_CHUNK_DURATION}s chunks.
        </p>
      </div>

      <p>Status: {status}</p>
      {progressPct!==null && (
        <div className="progress-wrapper">
          <div className="progress-bar"><div style={{ width: `${progressPct}%` }} /></div>
          <p className="progress-text">{progressText}</p>
        </div>
      )}

      {/* Latest transcription */}
      <div className="controls">
        <h3>Latest Transcription:</h3>
        <textarea 
          value={text} 
          readOnly 
          className="textarea"
          placeholder="Transcribed text will appear here..."
        />
      </div>

      {/* Latest transcription performace info */}
      {latestMetrics && (
        <div className="performance">
          <strong>RTF:</strong> {latestMetrics.rtf?.toFixed(2)}x &nbsp;|&nbsp; Total: {latestMetrics.total_ms} ms<br/>
          Preprocess {latestMetrics.preprocess_ms} ms · Encode {latestMetrics.encode_ms} ms · Decode {latestMetrics.decode_ms} ms · Tokenize {latestMetrics.tokenize_ms} ms
        </div>
      )}

      {/* Transcription history */}
      {transcriptions.length > 0 && (
        <div className="history">
          <h3>Transcription History ({transcriptions.length} files):</h3>
          <div style={{ maxHeight: '400px', overflowY: 'auto', border: '1px solid #ddd', borderRadius: '4px' }}>
            {transcriptions.map((trans) => (
              <div className="history-item" key={trans.id}>
                <div className="history-meta"><strong>{trans.filename}</strong><span>{trans.timestamp}</span></div>
                <div className="history-stats">Duration: {trans.duration.toFixed(1)}s | Words: {trans.wordCount}{trans.confidence && ` | Confidence: ${trans.confidence.toFixed(2)}`}{trans.metrics && ` | RTF: ${trans.metrics.rtf?.toFixed(2)}x`}</div>
                <div className="history-text">{trans.text}</div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
} 