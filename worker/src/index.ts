export interface Env {
  LIFEX_EMF_KV: KVNamespace;
  RATE_LIMIT_KV: KVNamespace;
  COMPUTE_BASE_URL?: string;
  COMPUTE_AUTH_TOKEN?: string;
  ALLOWED_ORIGIN: string;
  MAX_RUNS_PER_IP_PER_HOUR: string;
  ASSETS?: Fetcher;
}

interface EMFSimParams {
  scenario:
    | 'hocm_lvot_obstruction'
    | 'dcm_mr_failure'
    | 'apical_aneurysm_thrombus'
    | 'aortic_stenosis_concentric'
    | 'wpw_preexcitation'
    | 'rbbb_strain'
    | 'hfpef_hypertensive'
    | 'afib_tachycardia'
    | 'post_crt_scar'
    | 'rv_apical_pacing'
    | 'amyloid_restrictive'
    | 'brugada_epicardial'
    | 'takotsubo_apical_ballooning'
    | 'athlete_eccentric_lvh'
    | 'cardiac_sarcoidosis_patch'
    | 'long_qt_repolarization'
    | 'peripartum_cardiomyopathy'
    | 'fabry_concentric_hypertrophy'
    | 'lvnc_hypertrabeculated'
    | 'chagas_apical_fibrosis'
    | 'sinus_healthy'
    | 'lbbb_dyssynchrony'
    | 'ischemic_scar'
    | 'crt_pacing';
  heart_rate_bpm: number;
  conduction_scale: number;
  active_tension_kpa: number;
  afterload_mmhg: number;
  wall_stiffness_kpa: number;
}

const VALID_FILES = new Set([
  'metrics.json',
  'bundle_0.json',
  'bundle_1.json',
  'bundle_2.json',
  'bundle_3.json',
]);

function corsHeaders(env: Env): Record<string, string> {
  return {
    'Access-Control-Allow-Origin': env.ALLOWED_ORIGIN || '*',
    'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type, Authorization',
  };
}

function jsonResp(data: unknown, status: number, env: Env): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json; charset=utf-8', ...corsHeaders(env) },
  });
}

function normalize(raw: Partial<EMFSimParams>): EMFSimParams {
  const sRaw = String(raw.scenario ?? 'sinus_healthy').toLowerCase().trim();
  const scenario: EMFSimParams['scenario'] =
    sRaw === 'hocm_lvot_obstruction'
      ? 'hocm_lvot_obstruction'
      : sRaw === 'dcm_mr_failure'
      ? 'dcm_mr_failure'
      : sRaw === 'apical_aneurysm_thrombus'
      ? 'apical_aneurysm_thrombus'
      : sRaw === 'aortic_stenosis_concentric'
      ? 'aortic_stenosis_concentric'
      : sRaw === 'wpw_preexcitation'
      ? 'wpw_preexcitation'
      : sRaw === 'rbbb_strain'
      ? 'rbbb_strain'
      : sRaw === 'hfpef_hypertensive'
      ? 'hfpef_hypertensive'
      : sRaw === 'afib_tachycardia'
      ? 'afib_tachycardia'
      : sRaw === 'post_crt_scar'
      ? 'post_crt_scar'
      : sRaw === 'rv_apical_pacing'
      ? 'rv_apical_pacing'
      : sRaw === 'amyloid_restrictive'
      ? 'amyloid_restrictive'
      : sRaw === 'brugada_epicardial'
      ? 'brugada_epicardial'
      : sRaw === 'takotsubo_apical_ballooning'
      ? 'takotsubo_apical_ballooning'
      : sRaw === 'athlete_eccentric_lvh'
      ? 'athlete_eccentric_lvh'
      : sRaw === 'cardiac_sarcoidosis_patch'
      ? 'cardiac_sarcoidosis_patch'
      : sRaw === 'long_qt_repolarization'
      ? 'long_qt_repolarization'
      : sRaw === 'peripartum_cardiomyopathy'
      ? 'peripartum_cardiomyopathy'
      : sRaw === 'fabry_concentric_hypertrophy'
      ? 'fabry_concentric_hypertrophy'
      : sRaw === 'lvnc_hypertrabeculated'
      ? 'lvnc_hypertrabeculated'
      : sRaw === 'chagas_apical_fibrosis'
      ? 'chagas_apical_fibrosis'
      : sRaw === 'lbbb_dyssynchrony'
      ? 'lbbb_dyssynchrony'
      : sRaw === 'ischemic_scar'
      ? 'ischemic_scar'
      : sRaw === 'crt_pacing'
      ? 'crt_pacing'
      : 'sinus_healthy';
  const heart_rate_bpm = Number(Math.min(Math.max(Number(raw.heart_rate_bpm ?? 72), 50), 120).toFixed(0));
  const conduction_scale = Number(Math.min(Math.max(Number(raw.conduction_scale ?? 1.0), 0.5), 1.6).toFixed(2));
  const active_tension_kpa = Number(Math.min(Math.max(Number(raw.active_tension_kpa ?? 125), 65), 200).toFixed(0));
  const afterload_mmhg = Number(Math.min(Math.max(Number(raw.afterload_mmhg ?? 90), 60), 150).toFixed(0));
  const wall_stiffness_kpa = Number(Math.min(Math.max(Number(raw.wall_stiffness_kpa ?? 14.0), 8.0), 35.0).toFixed(1));
  return {
    scenario,
    heart_rate_bpm,
    conduction_scale,
    active_tension_kpa,
    afterload_mmhg,
    wall_stiffness_kpa,
  };
}

async function caseKeyOf(p: EMFSimParams): Promise<string> {
  const canonical =
    `lifexemf1|s=${p.scenario}|hr=${p.heart_rate_bpm.toFixed(0)}|cv=${p.conduction_scale.toFixed(2)}|` +
    `ta=${p.active_tension_kpa.toFixed(0)}|al=${p.afterload_mmhg.toFixed(0)}|st=${p.wall_stiffness_kpa.toFixed(1)}`;
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(canonical));
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('')
    .slice(0, 16);
}

function buildUrls(caseKey: string) {
  return {
    metrics: `/api/results/${caseKey}/metrics.json`,
    bundles: [
      `/api/results/${caseKey}/bundle_0.json`,
      `/api/results/${caseKey}/bundle_1.json`,
      `/api/results/${caseKey}/bundle_2.json`,
      `/api/results/${caseKey}/bundle_3.json`,
    ],
  };
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    if (request.method === 'OPTIONS') {
      return new Response(null, { status: 204, headers: corsHeaders(env) });
    }

    const url = new URL(request.url);
    const path = url.pathname;

    if (!path.startsWith('/api/')) {
      if (env.ASSETS) return env.ASSETS.fetch(request);
      return new Response('Not Found', { status: 404 });
    }

    if (path === '/api/health') {
      return jsonResp(
        {
          status: 'ok',
          service: 'lifex-cardiac-emf-cloud',
          solver: 'lifeX 2.1.0 + deal.II 9.6 + Trilinos 3D EMF (LDRBM + Monodomain EP + Orthotropic Mechanics + ALE CFD)',
          compute_configured: Boolean(env.COMPUTE_BASE_URL),
        },
        200,
        env
      );
    }

    if (path === '/api/cases' && request.method === 'GET') {
      const raw = await env.LIFEX_EMF_KV.get('index:cases');
      const kvList: Array<{ case_key: string }> = raw ? JSON.parse(raw) : [];
      let staticList: Array<{ case_key: string }> = [];
      if (env.ASSETS) {
        try {
          const sr = await env.ASSETS.fetch(new Request(new URL('/precomputed/index.json', request.url)));
          if (sr.ok) staticList = (await sr.json()) as Array<{ case_key: string }>;
        } catch {}
      }
      const seen = new Set(staticList.map((x) => x.case_key));
      return jsonResp({ cases: [...staticList, ...kvList.filter((x) => !seen.has(x.case_key))] }, 200, env);
    }

    const resMatch = path.match(/^\/api\/results\/([a-f0-9]{16})\/([a-z0-9_.-]+)$/);
    if (resMatch && (request.method === 'GET' || request.method === 'HEAD')) {
      const [, caseKey, fname] = resMatch;
      if (!VALID_FILES.has(fname)) return jsonResp({ error: 'Invalid file' }, 400, env);
      let val = await env.LIFEX_EMF_KV.get(`case:${caseKey}:${fname}`);
      if (!val && env.ASSETS) {
        try {
          const ar = await env.ASSETS.fetch(new Request(new URL(`/precomputed/${caseKey}/${fname}`, request.url)));
          if (ar.ok) val = await ar.text();
        } catch {}
      }
      if (!val) return jsonResp({ error: 'Not found in KV or Edge Assets' }, 404, env);
      return new Response(request.method === 'HEAD' ? null : val, {
        status: 200,
        headers: {
          'Content-Type': 'application/json; charset=utf-8',
          'Cache-Control': 'public, max-age=31536000, immutable',
          ...corsHeaders(env),
        },
      });
    }

    if (path === '/api/simulate' && request.method === 'POST') {
      let body: Partial<EMFSimParams> & { force?: boolean } = {};
      try {
        body = (await request.json()) as Partial<EMFSimParams> & { force?: boolean };
      } catch {
        return jsonResp({ error: 'Invalid JSON body' }, 400, env);
      }

      const params = normalize(body);
      const caseKey = await caseKeyOf(params);

      if (!body.force) {
        let cachedRaw = await env.LIFEX_EMF_KV.get(`case:${caseKey}:metrics.json`);
        if (!cachedRaw && env.ASSETS) {
          try {
            const ar = await env.ASSETS.fetch(new Request(new URL(`/precomputed/${caseKey}/metrics.json`, request.url)));
            if (ar.ok) cachedRaw = await ar.text();
          } catch {}
        }
        if (cachedRaw) {
          return jsonResp(
            {
              status: 'ok',
              cached: true,
              backend: 'cloudflare-kv-cache',
              case_key: caseKey,
              metrics: JSON.parse(cachedRaw),
              urls: buildUrls(caseKey),
            },
            200,
            env
          );
        }
      }

      if (!env.COMPUTE_BASE_URL) return jsonResp({ error: 'COMPUTE_BASE_URL missing' }, 503, env);

      const ip = request.headers.get('CF-Connecting-IP') || 'anon';
      const hourBucket = Math.floor(Date.now() / 3600000);
      const rlKey = `rl:lifexemf:${ip}:${hourBucket}`;
      const limit = Math.max(1, parseInt(env.MAX_RUNS_PER_IP_PER_HOUR || '30', 10));
      const used = parseInt((await env.RATE_LIMIT_KV.get(rlKey)) || '0', 10);
      if (used >= limit) return jsonResp({ error: `Hourly cloud quota reached (${limit}/hr).` }, 429, env);

      const base = env.COMPUTE_BASE_URL.replace(/\/$/, '');
      const headers: Record<string, string> = { 'Content-Type': 'application/json' };
      if (env.COMPUTE_AUTH_TOKEN) headers['Authorization'] = `Bearer ${env.COMPUTE_AUTH_TOKEN}`;

      const modalRes = await fetch(`${base}/simulate`, {
        method: 'POST',
        headers,
        body: JSON.stringify(params),
      });
      if (!modalRes.ok) {
        const errText = await modalRes.text();
        return jsonResp({ error: `lifeX Cloud EMF failed (${modalRes.status}): ${errText.slice(0, 600)}` }, 502, env);
      }

      const payload = (await modalRes.json()) as {
        metrics: { case_key?: string } & Record<string, unknown>;
        bundles: Record<string, unknown>;
      };

      try {
        const writes: Promise<void>[] = [
          env.LIFEX_EMF_KV.put(`case:${caseKey}:metrics.json`, JSON.stringify(payload.metrics)),
        ];
        for (const [bname, bdata] of Object.entries(payload.bundles || {})) {
          if (VALID_FILES.has(bname) && bdata) {
            writes.push(env.LIFEX_EMF_KV.put(`case:${caseKey}:${bname}`, JSON.stringify(bdata)));
          }
        }
        await Promise.all(writes);

        const idxRaw = await env.LIFEX_EMF_KV.get('index:cases');
        const idxList: Array<{ case_key: string }> = idxRaw ? JSON.parse(idxRaw) : [];
        const updated = [payload.metrics as { case_key: string }, ...idxList.filter((x) => x.case_key !== caseKey)].slice(0, 48);
        await Promise.all([
          env.LIFEX_EMF_KV.put('index:cases', JSON.stringify(updated)),
          env.RATE_LIMIT_KV.put(rlKey, String(used + 1), { expirationTtl: 3900 }),
        ]);
      } catch {}

      return jsonResp(
        {
          status: 'ok',
          cached: false,
          backend: 'modal-lifex-emf-3d',
          case_key: caseKey,
          metrics: payload.metrics,
          urls: buildUrls(caseKey),
        },
        200,
        env
      );
    }

    return jsonResp({ error: 'Not found' }, 404, env);
  },
};
