import {execFile} from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const CACHE_DIR = path.join(__dirname, '.cache');
const INDEX_HTML_PATH = path.join(__dirname, 'index.html');
const PORT = Number.parseInt(process.env.TEAMY_TTS_PREVIEW_PORT || '47321', 10);
const HOST = '127.0.0.1';

fs.mkdirSync(CACHE_DIR, {recursive: true});

const DEFAULT_SAMPLE_TEXT =
  'Super Factory Manager four point thirty-five eliminates capability lookup overhead, fixes the long-standing label gun chat spam, and brings crisp multi-provider narration to your local workflow.';

const PRESETS = [
  {
    id: 'sfm-changelog',
    label: 'SFM 4.35.0 Changelog',
    text: DEFAULT_SAMPLE_TEXT,
  },
  {
    id: 'eidos-restore',
    label: 'Eidos / Backblaze Story',
    text: 'At eight thirty PM, a single PowerShell variable collision wiped one hundred ninety-five thousand files. Seven and a half hours later, after pulling one hundred forty-six gigabytes from Backblaze Personal, every missing file was restored with zero overwrites.',
  },
  {
    id: 'technical-brief',
    label: 'Technical Brief',
    text: 'All six synthesis backends now share a single Rust command-line interface, acquiring short-lived credentials through the local Windows broker with zero keys written to disk.',
  },
  {
    id: 'pangram',
    label: 'Articulation Test',
    text: 'Sphinx of black quartz, judge my vow. Crisp pacing, clear sibilants, and natural cadence across numbers like 2026, 44.1 kilohertz, and 13.98 gibibytes.',
  },
];

const INITIAL_CARDS = [
  {
    id: 'glados-p2',
    title: 'Local CUDA GLaDOS',
    badge: 'LOCAL GPU',
    backend: 'glados',
    model: 'glados',
    voice: 'p2',
    models: ['glados'],
    defaultVoices: [
      {id: 'p2', name: 'GLaDOS (p2)'},
      {id: 'p1', name: 'GLaDOS (p1)'},
    ],
    supportsSpeed: true,
    notes: 'In-process CUDA-native neural synthesis (~60 ms).',
  },
  {
    id: 'windows-mark',
    title: 'Windows OneCore / SAPI',
    badge: 'LOCAL OS',
    backend: 'windows',
    model: '',
    voice: 'Microsoft Mark',
    models: [],
    defaultVoices: [
      {id: 'Microsoft Mark', name: 'Microsoft Mark (OneCore)'},
      {id: 'Microsoft Zira Desktop', name: 'Microsoft Zira Desktop (SAPI)'},
      {id: 'Microsoft David Desktop', name: 'Microsoft David Desktop (SAPI)'},
      {id: 'Microsoft Zira', name: 'Microsoft Zira (OneCore)'},
      {id: 'Microsoft David', name: 'Microsoft David (OneCore)'},
    ],
    supportsSpeed: true,
    notes: 'Native Win32 COM SAPI & OneCore, zero PowerShell.',
  },
  {
    id: 'fish-s3',
    title: 'Fish Audio',
    badge: 'CLOUD · BROKER',
    backend: 'fish',
    model: 's3-pro',
    voice: '',
    models: ['s3-pro', 's2.1-pro', 's1', 'speech-1.6', 'speech-1.5'],
    defaultVoices: [{id: '', name: 'Default Fish voice (no reference_id)'}],
    supportsSpeed: true,
    notes: 'Uses teamy-broker lease for configured Fish Audio op:// secret reference.',
  },
  {
    id: 'gemini-flash',
    title: 'Google AI Studio · Gemini TTS',
    badge: 'CLOUD · BROKER',
    backend: 'gemini',
    model: 'gemini-2.5-flash-preview-tts',
    voice: 'Iapetus',
    models: ['gemini-2.5-flash-preview-tts', 'gemini-2.5-pro-preview-tts'],
    defaultVoices: [
      {id: 'Iapetus', name: 'Iapetus (Clear)'},
      {id: 'Charon', name: 'Charon (Informative)'},
      {id: 'Kore', name: 'Kore (Firm)'},
      {id: 'Puck', name: 'Puck (Upbeat)'},
      {id: 'Fenrir', name: 'Fenrir (Excitable)'},
      {id: 'Zephyr', name: 'Zephyr (Bright)'},
      {id: 'Aoede', name: 'Aoede (Breezy)'},
      {id: 'Sulafat', name: 'Sulafat (Warm)'},
      {id: 'Sadaltager', name: 'Sadaltager (Knowledgeable)'},
      {id: 'Orus', name: 'Orus (Firm)'},
    ],
    supportsSpeed: false,
    notes: 'Uses teamy-broker lease for configured Gemini AI Studio op:// secret reference.',
  },
  {
    id: 'elevenlabs-flash',
    title: 'ElevenLabs',
    badge: 'CLOUD · BROKER',
    backend: 'elevenlabs',
    model: 'eleven_flash_v2_5',
    voice: 'JBFqnCBsd6RMkjVDRZzb',
    models: ['eleven_flash_v2_5', 'eleven_multilingual_v2', 'eleven_turbo_v2_5', 'eleven_v3'],
    defaultVoices: [{id: 'JBFqnCBsd6RMkjVDRZzb', name: 'George (Premade Default)'}],
    supportsSpeed: true,
    notes: 'Uses teamy-broker lease for configured ElevenLabs op:// secret reference.',
  },
];

// Track latest successful synthesis result per card ID (persisted across reloads via manifest.json)
const MANIFEST_PATH = path.join(CACHE_DIR, 'manifest.json');
function loadManifest() {
  try {
    if (fs.existsSync(MANIFEST_PATH)) {
      return JSON.parse(fs.readFileSync(MANIFEST_PATH, 'utf8'));
    }
  } catch {
    // Ignore corrupt manifest
  }
  return {samples: {}};
}
function saveManifest(manifest) {
  fs.writeFileSync(MANIFEST_PATH, JSON.stringify(manifest, null, 2));
}

function runTeamyTts(args, timeoutMs = 210_000) {
  return new Promise((resolve, reject) => {
    const started = Date.now();
    execFile(
      'teamy-tts.exe',
      args,
      {timeout: timeoutMs, maxBuffer: 16 * 1024 * 1024},
      (error, stdout, stderr) => {
        const elapsedMs = Date.now() - started;
        if (error) {
          const raw = (stderr || stdout || error.message || 'teamy-tts failed').trim();
          const detail = raw.replace(/\x1b\[[0-9;]*m/g, '');
          reject(new Error(detail));
          return;
        }
        resolve({stdout: stdout.trim(), stderr: stderr.trim(), elapsedMs});
      },
    );
  });
}

function inspectWavFile(filePath) {
  const buf = fs.readFileSync(filePath);
  if (buf.length < 44 || buf.toString('ascii', 0, 4) !== 'RIFF') {
    throw new Error('Generated file is not a valid RIFF/WAVE file');
  }
  let offset = 12;
  let sampleRateHz = 0;
  let byteRate = 0;
  let channels = 1;
  let dataLen = 0;
  while (offset + 8 <= buf.length) {
    const id = buf.toString('ascii', offset, offset + 4);
    const size = buf.readUInt32LE(offset + 4);
    const payload = offset + 8;
    if (id === 'fmt ') {
      channels = buf.readUInt16LE(payload + 2);
      sampleRateHz = buf.readUInt32LE(payload + 4);
      byteRate = buf.readUInt32LE(payload + 8);
      offset = payload + size + (size & 1);
    } else if (id === 'data') {
      dataLen = Math.min(size || buf.length - payload, buf.length - payload);
      break;
    } else {
      offset = payload + size + (size & 1);
    }
  }
  const durationSec = byteRate > 0 ? dataLen / byteRate : 0;
  return {sizeBytes: buf.length, sampleRateHz, channels, durationSec};
}

function buildCliPreview(args) {
  const quote = s => (/[\s"'`]/.test(s) ? `"${s.replace(/"/g, '\\"')}"` : s);
  return `teamy-tts ${args.map(quote).join(' ')}`;
}

async function synthesizeSample({cardId, backend, model, voice, speed, text}) {
  if (!backend || !text || !text.trim()) {
    throw new Error('Both backend and non-empty text are required.');
  }
  const hash = crypto
    .createHash('sha256')
    .update(JSON.stringify({backend, model: model || '', voice: voice || '', speed: speed || 1, text}))
    .digest('hex')
    .slice(0, 12);
  const safeCard = String(cardId || backend).replace(/[^a-zA-Z0-9_-]/g, '_');
  const filename = `${safeCard}-${hash}.wav`;
  const outputPath = path.join(CACHE_DIR, filename);

  const cliArgs = ['write', '--backend', String(backend)];
  if (model && String(model).trim()) {
    cliArgs.push('--model', String(model).trim());
  }
  if (voice && String(voice).trim()) {
    cliArgs.push('--voice', String(voice).trim());
  }
  const numSpeed = Number(speed);
  if (Number.isFinite(numSpeed) && Math.abs(numSpeed - 1.0) > 0.001 && backend !== 'gemini') {
    cliArgs.push('--speed', numSpeed.toFixed(2));
  }
  cliArgs.push('--output', outputPath, text.trim());

  const {elapsedMs} = await runTeamyTts(cliArgs);
  const wav = inspectWavFile(outputPath);

  const displayArgs = cliArgs.map(arg => (arg === outputPath ? `${safeCard}.wav` : arg));
  const record = {
    cardId: safeCard,
    backend,
    model: model || '',
    voice: voice || '',
    speed: Number.isFinite(numSpeed) ? numSpeed : 1.0,
    text: text.trim(),
    filename,
    audioUrl: `/audio/${encodeURIComponent(filename)}`,
    elapsedMs,
    durationSec: Number(wav.durationSec.toFixed(2)),
    sampleRateHz: wav.sampleRateHz,
    channels: wav.channels,
    sizeBytes: wav.sizeBytes,
    command: buildCliPreview(displayArgs),
    generatedAt: new Date().toISOString(),
  };

  const manifest = loadManifest();
  manifest.samples[safeCard] = record;
  saveManifest(manifest);
  return record;
}

function sendJson(res, status, data) {
  const body = JSON.stringify(data);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
  });
  res.end(body);
}

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    let body = '';
    req.on('data', chunk => {
      body += chunk;
      if (body.length > 256 * 1024) {
        reject(new Error('Request body too large'));
      }
    });
    req.on('end', () => {
      try {
        resolve(body ? JSON.parse(body) : {});
      } catch (err) {
        reject(new Error(`Invalid JSON body: ${err.message}`));
      }
    });
    req.on('error', reject);
  });
}

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url || '/', `http://${HOST}:${PORT}`);

    if (req.method === 'GET' && url.pathname === '/') {
      const html = fs.readFileSync(INDEX_HTML_PATH, 'utf8');
      res.writeHead(200, {'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store'});
      res.end(html);
      return;
    }

    if (req.method === 'GET' && url.pathname === '/api/bootstrap') {
      const manifest = loadManifest();
      // Drop entries whose WAV file no longer exists on disk
      const validSamples = {};
      for (const [k, v] of Object.entries(manifest.samples || {})) {
        if (v && v.filename && fs.existsSync(path.join(CACHE_DIR, v.filename))) {
          validSamples[k] = v;
        }
      }
      sendJson(res, 200, {
        defaultText: DEFAULT_SAMPLE_TEXT,
        presets: PRESETS,
        cards: INITIAL_CARDS,
        samples: validSamples,
      });
      return;
    }

    if (req.method === 'GET' && url.pathname === '/api/voices') {
      const backend = url.searchParams.get('backend') || 'windows';
      const selfOnly = url.searchParams.get('selfOnly') === 'true';
      const search = url.searchParams.get('search') || '';
      const args = ['--output-format', 'json', 'voices', '--backend', backend];
      if (selfOnly) args.push('--self-only');
      if (search.trim()) args.push('--search', search.trim());
      const {stdout} = await runTeamyTts(args, 120_000);
      const parsed = JSON.parse(stdout);
      sendJson(res, 200, parsed);
      return;
    }

    if (req.method === 'POST' && url.pathname === '/api/synthesize') {
      const body = await readJsonBody(req);
      const record = await synthesizeSample(body);
      sendJson(res, 200, {ok: true, sample: record});
      return;
    }

    if (req.method === 'GET' && url.pathname.startsWith('/audio/')) {
      const name = path.basename(decodeURIComponent(url.pathname.slice('/audio/'.length)));
      if (!name.endsWith('.wav')) {
        res.writeHead(404);
        res.end('Not found');
        return;
      }
      const filePath = path.join(CACHE_DIR, name);
      if (!fs.existsSync(filePath)) {
        res.writeHead(404);
        res.end('Audio file not found');
        return;
      }
      const stat = fs.statSync(filePath);
      res.writeHead(200, {
        'Content-Type': 'audio/wav',
        'Content-Length': stat.size,
        'Accept-Ranges': 'bytes',
        'Cache-Control': 'public, max-age=3600',
      });
      fs.createReadStream(filePath).pipe(res);
      return;
    }

    res.writeHead(404, {'Content-Type': 'text/plain; charset=utf-8'});
    res.end('Not found');
  } catch (error) {
    sendJson(res, 500, {ok: false, error: error instanceof Error ? error.message : String(error)});
  }
});

// Optional CLI mode: `node server.mjs --pregenerate` synthesizes all cards once then exits
if (process.argv.includes('--pregenerate')) {
  (async () => {
    for (const card of INITIAL_CARDS) {
      process.stdout.write(`Pre-generating ${card.id} (${card.backend})... `);
      try {
        const rec = await synthesizeSample({
          cardId: card.id,
          backend: card.backend,
          model: card.model,
          voice: card.voice,
          speed: 1.0,
          text: DEFAULT_SAMPLE_TEXT,
        });
        console.log(`OK (${rec.elapsedMs}ms, ${rec.durationSec}s, ${rec.sampleRateHz} Hz)`);
      } catch (err) {
        console.log(`ERROR: ${err.message}`);
      }
    }
    process.exit(0);
  })();
} else {
  server.listen(PORT, HOST, () => {
    console.log(`teamy-tts preview studio listening on http://${HOST}:${PORT}`);
  });
}
