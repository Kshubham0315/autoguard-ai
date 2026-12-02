const API_BASE = '/api/v1';

class ApiClient {
  private token: string | null = localStorage.getItem('autoguard_token');

  setToken(token: string | null) {
    this.token = token;
    if (token) localStorage.setItem('autoguard_token', token);
    else localStorage.removeItem('autoguard_token');
  }

  getToken(): string | null {
    return this.token;
  }

  async request<T>(path: string, options: RequestInit = {}): Promise<T> {
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
      ...(options.headers as Record<string, string> || {}),
    };
    if (this.token) {
      headers['Authorization'] = `Bearer ${this.token}`;
    }
    const res = await fetch(`${API_BASE}${path}`, { ...options, headers });
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      const msg = errBody?.detail?.error?.message || errBody?.detail || `HTTP ${res.status}`;
      throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
    }
    return res.json();
  }

  login(username: string, password: string) {
    return this.request<{ access_token: string; username: string; role: string }>('/auth/login', {
      method: 'POST',
      body: JSON.stringify({ username, password }),
    });
  }

  getModels() {
    return this.request<any[]>('/models');
  }

  getWindows(modelId: string) {
    return this.request<any[]>(`/observability/${modelId}/windows`);
  }

  computeWindow(modelId: string) {
    return this.request<any>(`/observability/${modelId}/window`, { method: 'POST' });
  }

  getDrifts(modelId: string) {
    return this.request<any[]>(`/observability/${modelId}/drifts`);
  }

  runDriftCheck(modelId: string) {
    return this.request<any>(`/observability/${modelId}/drift-check`, { method: 'POST', body: JSON.stringify({ window_size: 200 }) });
  }

  getEarlyWarning(modelId: string) {
    return this.request<any>(`/observability/${modelId}/early-warning`);
  }

  getIncidents() {
    return this.request<any[]>('/incidents');
  }

  investigateModel(modelId: string) {
    return this.request<any>(`/incidents/${modelId}/investigate`, { method: 'POST' });
  }

  updateIncidentStatus(id: string, status: string, note: string) {
    return this.request<any>(`/incidents/${id}/status`, { method: 'PATCH', body: JSON.stringify({ status, note }) });
  }

  runAgentWorkflow(modelId: string, autoRetrain = true) {
    return this.request<any>('/agents/run', { method: 'POST', body: JSON.stringify({ model_id: modelId, auto_retrain: autoRetrain, seed: 42 }) });
  }

  getAgentExecutions() {
    return this.request<any[]>('/agents/executions');
  }

  runSimulation(payload: any) {
    return this.request<any>('/digital-twin/simulate', { method: 'POST', body: JSON.stringify(payload) });
  }

  getSimulations(modelId?: string) {
    return this.request<any[]>(`/digital-twin/experiments${modelId ? `?model_id=${modelId}` : ''}`);
  }

  runChaos(modelId: string, scenarioName: string) {
    return this.request<any>('/chaos/run', { method: 'POST', body: JSON.stringify({ model_id: modelId, scenario_name: scenarioName, seed: 42 }) });
  }

  retrainModel(modelId: string, algorithm: string) {
    return this.request<any>('/recovery/retrain', { method: 'POST', body: JSON.stringify({ model_id: modelId, algorithm, seed: 42 }) });
  }

  getTrainingRuns(modelId?: string) {
    return this.request<any[]>(`/recovery/training-runs${modelId ? `?model_id=${modelId}` : ''}`);
  }

  evaluateChallenger(modelId: string, challengerId: string) {
    return this.request<any>(`/recovery/evaluate/${modelId}/${challengerId}`, { method: 'POST' });
  }

  getEvaluations(modelId?: string) {
    return this.request<any[]>(`/recovery/evaluations${modelId ? `?model_id=${modelId}` : ''}`);
  }

  getPromotions(modelId?: string) {
    return this.request<any[]>(`/recovery/promotions${modelId ? `?model_id=${modelId}` : ''}`);
  }

  approvePromotion(id: string, reason = 'Approved via Command Center') {
    return this.request<any>(`/recovery/promotions/${id}/approve`, { method: 'POST', body: JSON.stringify({ reason }) });
  }

  rejectPromotion(id: string, reason = 'Rejected via Command Center') {
    return this.request<any>(`/recovery/promotions/${id}/reject`, { method: 'POST', body: JSON.stringify({ reason }) });
  }

  rollbackModel(modelId: string, reason = 'Manual rollback via Command Center') {
    return this.request<any>('/recovery/rollback', { method: 'POST', body: JSON.stringify({ model_id: modelId, reason }) });
  }

  getMemories() {
    return this.request<any[]>('/memory');
  }

  searchMemories(q: string) {
    return this.request<any[]>(`/memory/search?q=${encodeURIComponent(q)}`);
  }

  getAuditEvents() {
    return this.request<any[]>('/audit');
  }

  getSettings() {
    return this.request<Record<string, any>>('/settings');
  }

  updateSetting(key: string, value_json: Record<string, any>) {
    return this.request<Record<string, any>>(`/settings/${key}`, { method: 'PUT', body: JSON.stringify({ value_json }) });
  }
}

export const api = new ApiClient();
