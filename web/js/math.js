// Method formulas, typeset with KaTeX in the app and with Typst math in PDF
// reports. Each entry keeps both notations side by side so they stay in sync.

export const FORMULAS = {
  fmriprior: { label: 'fMRI-weighted minimum norm (Liu, Belliveau & Dale 1998)',
    tex: String.raw`\hat{\mathbf j}=RG^\top\big(GRG^\top+\lambda^2 C\big)^{-1}\mathbf b,\quad R_{ii}=d_i\,w_i,\;w_i=\begin{cases}1 & z_i\ge z_{\text{thr}}\\ w_0 & \text{otherwise}\end{cases}`,
    typ: String.raw`hat(bold(j)) = R G^T (G R G^T + lambda^2 C)^(-1) bold(b), R_(i i) = d_i w_i, w_i = cases(1 & z_i >= z_"thr", w_0 & "otherwise")` },
  ridgegcv: { label: 'Ridge classifier with leave-one-out choice of α (scikit-learn RidgeClassifierCV)',
    tex: String.raw`\hat{\mathbf c}_\alpha=(K+\alpha I)^{-1}\mathbf y,\; K=\tilde X\tilde X^\top;\quad e^{\text{LOO}}_i=\frac{\hat c_{\alpha,i}}{[(K+\alpha I)^{-1}]_{ii}},\;\alpha^*=\arg\min_\alpha\sum_i (e^{\text{LOO}}_i)^2`,
    typ: String.raw`hat(bold(c))_alpha = (K + alpha I)^(-1) bold(y), K = tilde(X) tilde(X)^T; e^"LOO"_i = hat(c)_(alpha,i) / [(K + alpha I)^(-1)]_(i i), alpha^* = arg min_alpha sum_i (e^"LOO"_i)^2` },
  borecon: { label: 'Leave-out reconstruction score (BrainOmni tokenizer)',
    tex: String.raw`\hat x_{c,w}=D\big(E(\{x_{c',w}\}_{c'\notin G(c)}),\,s_c\big),\quad r_{c,w}=\operatorname{corr}(z(x_{c,w}),\hat x_{c,w}),\quad z_c=\frac{\operatorname{med}_w r_{c,w}-\operatorname{med}_{c'}\operatorname{med}_w r_{c',w}}{1.4826\,\mathrm{MAD}}`,
    typ: String.raw`hat(x)_(c,w) = D(E({x_(c',w)}_(c' in.not G(c))), s_c), r_(c,w) = "corr"(z(x_(c,w)), hat(x)_(c,w)), z_c = ("med"_w r_(c,w) - "med"_(c') "med"_w r_(c',w)) / (1.4826 "MAD")` },
  fusion: { label: 'MEG/EEG–fMRI representational fusion (Cichy et al. 2014) on foundation-model tokens',
    tex: String.raw`D^{\text{M}}_{ij}(t)=1-\operatorname{corr}\big(\bar{\mathbf e}^{\text{M}}_i(t),\bar{\mathbf e}^{\text{M}}_j(t)\big),\quad D^{\text{F}}_{ij}(a)=1-\operatorname{corr}\big(\bar{\mathbf e}^{\text{F}}_i(a),\bar{\mathbf e}^{\text{F}}_j(a)\big),\quad \rho(a,t)=\operatorname{Spearman}\big(\{D^{\text{M}}_{ij}(t)\}_{i<j},\{D^{\text{F}}_{ij}(a)\}_{i<j}\big)`,
    typ: String.raw`D^"M"_(i j)(t) = 1 - "corr"(macron(bold(e))^"M"_i (t), macron(bold(e))^"M"_j (t)), D^"F"_(i j)(a) = 1 - "corr"(macron(bold(e))^"F"_i (a), macron(bold(e))^"F"_j (a)), rho(a,t) = "Spearman"({D^"M"_(i j)(t)}_(i<j), {D^"F"_(i j)(a)}_(i<j))` },
  mantel: { label: 'MEG–fMRI network similarity (Mantel test)',
    tex: String.raw`r=\operatorname{corr}\big(\{A_{ij}\}_{i<j},\{B_{ij}\}_{i<j}\big),\quad p=\frac{1+\#\{\pi: r(A,B_{\pi\pi})\ge r\}}{1+N_\pi}`,
    typ: String.raw`r = "corr"({A_(i j)}_(i<j), {B_(i j)}_(i<j)), p = (1 + \#{pi: r(A, B_(pi pi)) >= r}) / (1 + N_pi)` },
  glm: { label: 'First-level GLM (SPM HRF, cosine drift, AR(1) pre-whitening)',
    tex: String.raw`\mathbf y=X\boldsymbol\beta+\boldsymbol\varepsilon,\;\varepsilon_t=\rho\,\varepsilon_{t-1}+\eta_t;\quad t=\frac{\mathbf c^\top\hat{\boldsymbol\beta}}{\sqrt{\hat\sigma^2\,\mathbf c^\top(\tilde X^\top\tilde X)^{-1}\mathbf c}},\;z=\Phi^{-1}\!\big(F_{t,\nu}(t)\big)`,
    typ: String.raw`bold(y) = X bold(beta) + bold(epsilon), epsilon_t = rho epsilon_(t-1) + eta_t; t = (bold(c)^T hat(bold(beta))) / sqrt(hat(sigma)^2 bold(c)^T (tilde(X)^T tilde(X))^(-1) bold(c)), z = Phi^(-1)(F_(t,nu)(t))` },
  fclean: { label: 'Resting-state cleaning and connectivity (nilearn signal.clean, Ledoit–Wolf)',
    tex: String.raw`\tilde{\mathbf x}=\big(I-QQ^\top\big)\,\mathcal B_{[f_l,f_h]}\big(\mathrm{detrend}(\mathbf x)\big),\;Q=\operatorname{orth}\,\mathcal B(C);\quad r_{ij}=\frac{\hat\Sigma^{\mathrm{LW}}_{ij}}{\sqrt{\hat\Sigma^{\mathrm{LW}}_{ii}\hat\Sigma^{\mathrm{LW}}_{jj}}}`,
    typ: String.raw`tilde(bold(x)) = (I - Q Q^T) cal(B)_([f_l, f_h]) ("detrend"(bold(x))), Q = "orth" cal(B)(C); r_(i j) = hat(Sigma)^"LW"_(i j) / sqrt(hat(Sigma)^"LW"_(i i) hat(Sigma)^"LW"_(j j))` },
  morlet: { label: 'Morlet time-frequency power and inter-trial coherence',
    tex: String.raw`w_f(t)=A\,e^{2\pi i f t}e^{-t^2/2\sigma_t^2},\;\sigma_t=\frac{n_c}{2\pi f};\quad P(f,t)=\frac1N\sum_n|x_n * w_f|^2,\quad \mathrm{ITC}(f,t)=\Big|\frac1N\sum_n\frac{x_n*w_f}{|x_n*w_f|}\Big|`,
    typ: String.raw`w_f (t) = A e^(2 pi i f t) e^(-t^2 \/ 2 sigma_t^2), sigma_t = n_c / (2 pi f); P(f,t) = 1/N sum_n |x_n * w_f|^2, "ITC"(f,t) = |1/N sum_n (x_n * w_f) / (|x_n * w_f|)|` },
  cluster: { label: 'Cluster-based permutation test (Maris & Oostenveld 2007)',
    tex: String.raw`S_c=\sum_{(t,ch)\in c}T(t,ch),\;|T|>T_{\text{thr}};\quad p_c=\frac{\#\{\pi:\max_{c'}|S_{c'}^{\pi}|\ge|S_c|\}}{N_\pi}`,
    typ: String.raw`S_c = sum_((t,"ch") in c) T(t,"ch"), |T| > T_"thr"; p_c = (\#{pi: max_(c') |S_(c')^pi| >= |S_c|}) / N_pi` },
  decoding: { label: 'Time-resolved decoding (shrinkage LDA, cross-validated ROC AUC)',
    tex: String.raw`\mathbf w=\hat\Sigma_{\text{LW}}^{-1}(\boldsymbol\mu_1-\boldsymbol\mu_0),\quad \hat\Sigma_{\text{LW}}=(1-\alpha)S+\alpha\,\tfrac{\operatorname{tr}S}{p}I,\quad \mathrm{AUC}(t)=P\big(\mathbf w^\top\mathbf x_1(t)>\mathbf w^\top\mathbf x_0(t)\big)`,
    typ: String.raw`bold(w) = hat(Sigma)_"LW"^(-1) (bold(mu)_1 - bold(mu)_0), hat(Sigma)_"LW" = (1-alpha) S + alpha ("tr" S)/p I, "AUC"(t) = P(bold(w)^T bold(x)_1 (t) > bold(w)^T bold(x)_0 (t))` },
  dics: { label: 'DICS beamformer (unit-noise-gain, max-power orientation)',
    tex: String.raw`\mathbf w_r=\frac{C^{-1}\mathbf l_r}{\sqrt{\mathbf l_r^\top C^{-2}\mathbf l_r}},\;C=\operatorname{Re}\,\mathrm{CSD}(f)+\lambda I;\quad \Delta P_r=10\log_{10}\frac{\mathbf w_r^\top C_{\text{act}}\mathbf w_r}{\mathbf w_r^\top C_{\text{base}}\mathbf w_r}`,
    typ: String.raw`bold(w)_r = (C^(-1) bold(l)_r) / sqrt(bold(l)_r^T C^(-2) bold(l)_r), C = "Re" "CSD"(f) + lambda I; Delta P_r = 10 log_10 (bold(w)_r^T C_"act" bold(w)_r) / (bold(w)_r^T C_"base" bold(w)_r)` },
  spindle: { label: 'Sleep spindles (Lacourse et al. 2018) and slow waves',
    tex: String.raw`\text{spindle}(t)\!:\;\frac{P_{\sigma}(t)}{P_{1\text{–}30}(t)}\ge 0.2\;\wedge\;\rho\big(x_\sigma,x_{1\text{–}30}\big)_{0.3\,\mathrm s}\ge 0.65\;\wedge\;\mathrm{RMS}_\sigma(t)\ge \bar r+1.5\,s_r`,
    typ: String.raw`"spindle"(t): P_sigma(t) / P_(1-30)(t) >= 0.2 and rho(x_sigma, x_(1-30))_(0.3 s) >= 0.65 and "RMS"_sigma(t) >= macron(r) + 1.5 s_r` },
  eegbem: { label: 'Three-layer BEM EEG forward model (linear collocation, isolated-problem approach)',
    tex: String.raw`\frac{\sigma_k^-+\sigma_k^+}{2}V(\mathbf r)=\sigma_0V_\infty(\mathbf r)-\frac{1}{4\pi}\sum_{j}(\sigma_j^--\sigma_j^+)\!\int_{S_j}\!V(\mathbf r')\,d\Omega_{\mathbf r}(\mathbf r')`,
    typ: String.raw`(sigma_k^- + sigma_k^+)/2 V(bold(r)) = sigma_0 V_oo (bold(r)) - 1/(4 pi) sum_j (sigma_j^- - sigma_j^+) integral_(S_j) V(bold(r)') d Omega_(bold(r))(bold(r)')` },
  hmm: { label: 'Hidden Markov model of brain states (Baum–Welch EM)',
    tex: String.raw`p(\mathbf x_t\mid s_t{=}k)=\mathcal N(\mathbf x_t;\boldsymbol\mu_k,\boldsymbol\Sigma_k),\quad P(s_t{=}j\mid s_{t-1}{=}i)=A_{ij},\quad \boldsymbol\Sigma_k=\frac{\sum_t\gamma_{tk}\,\tilde{\mathbf x}_t\tilde{\mathbf x}_t^{\!\top}}{\sum_t\gamma_{tk}}`,
    typ: String.raw`p(bold(x)_t | s_t = k) = cal(N)(bold(x)_t; bold(mu)_k, bold(Sigma)_k), quad P(s_t = j | s_(t-1) = i) = A_(i j), quad bold(Sigma)_k = (sum_t gamma_(t k) tilde(bold(x))_t tilde(bold(x))_t^top) / (sum_t gamma_(t k))` },
  welch: { label: 'Welch power spectral density',
    tex: String.raw`\hat S_{xx}(f)=\frac{1}{K\,U}\sum_{k=1}^{K}\Big|\sum_{n} w[n]\,x_k[n]\,e^{-i2\pi f n/f_s}\Big|^2`,
    typ: String.raw`hat(S)_(x x)(f) = 1/(K U) sum_(k=1)^K abs(sum_n w[n] x_k [n] e^(-i 2 pi f n \/ f_s))^2` },
  fir: { label: 'Zero-phase FIR filtering (Hamming-windowed sinc, MNE design)',
    tex: String.raw`y = h \ast x \ast h^{\leftarrow},\qquad H(e^{i\omega}) = |H(e^{i\omega})|^2\;\text{(linear phase, no delay)}`,
    typ: String.raw`y = h ast x ast h^arrow.l, quad H(e^(i omega)) = abs(H(e^(i omega)))^2` },
  ica: { label: 'Independent component analysis (FastICA, log-cosh contrast)',
    tex: String.raw`\mathbf x(t)=\mathbf A\,\mathbf s(t),\quad \hat{\mathbf s}(t)=\mathbf W\mathbf x(t),\quad G(u)=\tfrac{1}{a}\log\cosh(a u)`,
    typ: String.raw`bold(x)(t) = bold(A) bold(s)(t), quad hat(bold(s))(t) = bold(W) bold(x)(t), quad G(u) = 1/a log cosh(a u)` },
  evoked: { label: 'Evoked response and global field power',
    tex: String.raw`\bar x_c(t)=\frac1N\sum_{n=1}^{N}x_{c,n}(t),\qquad \mathrm{GFP}(t)=\sqrt{\frac1C\sum_{c=1}^{C}\bar x_c(t)^2}`,
    typ: String.raw`macron(x)_c (t) = 1/N sum_(n=1)^N x_(c,n)(t), quad "GFP"(t) = sqrt(1/C sum_(c=1)^C macron(x)_c (t)^2)` },
  meshnet: { label: 'brainchop MeshNet layer (dilated 3-D convolution)',
    tex: String.raw`\mathbf h^{(l+1)}=\mathrm{ELU}\!\left(\mathrm{BN}\!\left(\mathbf W^{(l)} \ast_{d_l} \mathbf h^{(l)}\right)\right),\quad d_l\in\{1,2,4,8,16,8,4,2,1\}`,
    typ: String.raw`bold(h)^((l+1)) = "ELU"("BN"(bold(W)^((l)) ast_(d_l) bold(h)^((l)))), quad d_l in {1,2,4,8,16,8,4,2,1}` },
  icp: { label: 'Coregistration (robust point-to-plane ICP)',
    tex: String.raw`\min_{\mathbf R,\mathbf t}\sum_i w_i\,\rho\!\left(\big(\mathbf R\mathbf p_i+\mathbf t-\mathbf q_i\big)^{\!\top}\mathbf n_i\right)`,
    typ: String.raw`min_(bold(R), bold(t)) sum_i w_i rho((bold(R) bold(p)_i + bold(t) - bold(q)_i)^top bold(n)_i)` },
  mne: { label: 'Minimum-norm estimate',
    tex: String.raw`\hat{\mathbf J}=\mathbf R\mathbf G^{\top}\left(\mathbf G\mathbf R\mathbf G^{\top}+\lambda^2\mathbf C\right)^{-1}\mathbf y,\qquad \lambda^2=1/\mathrm{SNR}^2`,
    typ: String.raw`hat(bold(J)) = bold(R) bold(G)^top (bold(G) bold(R) bold(G)^top + lambda^2 bold(C))^(-1) bold(y), quad lambda^2 = 1 \/ "SNR"^2` },
  dspm: { label: 'dSPM noise normalisation',
    tex: String.raw`z_i(t)=\frac{\hat{\jmath}_i(t)}{\sqrt{\left[\mathbf M\mathbf C\mathbf M^{\top}\right]_{ii}}},\qquad \mathbf M=\mathbf R\mathbf G^{\top}\left(\mathbf G\mathbf R\mathbf G^{\top}+\lambda^2\mathbf C\right)^{-1}`,
    typ: String.raw`z_i (t) = (hat(j)_i (t)) / sqrt([bold(M) bold(C) bold(M)^top]_(i i)), quad bold(M) = bold(R) bold(G)^top (bold(G) bold(R) bold(G)^top + lambda^2 bold(C))^(-1)` },
  lcmv: { label: 'LCMV beamformer',
    tex: String.raw`\mathbf w_i=\frac{\mathbf C_d^{-1}\mathbf l_i}{\mathbf l_i^{\top}\mathbf C_d^{-1}\mathbf l_i}`,
    typ: String.raw`bold(w)_i = (bold(C)_d^(-1) bold(l)_i) / (bold(l)_i^top bold(C)_d^(-1) bold(l)_i)` },
  wpli: { label: 'Weighted phase-lag index',
    tex: String.raw`\mathrm{wPLI}_{xy}=\frac{\left|\mathbb E\{\Im S_{xy}\}\right|}{\mathbb E\{|\Im S_{xy}|\}}`,
    typ: String.raw`"wPLI"_(x y) = abs(EE{Im S_(x y)}) / (EE{abs(Im S_(x y))})` },
  coh: { label: 'Coherence and phase-locking value',
    tex: String.raw`C_{xy}=\frac{|\mathbb E\{S_{xy}\}|}{\sqrt{\mathbb E\{S_{xx}\}\,\mathbb E\{S_{yy}\}}},\qquad \mathrm{PLV}_{xy}=\left|\mathbb E\{e^{i(\phi_x-\phi_y)}\}\right|`,
    typ: String.raw`C_(x y) = abs(EE{S_(x y)}) / sqrt(EE{S_(x x)} EE{S_(y y)}), quad "PLV"_(x y) = abs(EE{e^(i(phi_x - phi_y))})` },
  aec: { label: 'Amplitude envelope correlation (orthogonalised)',
    tex: String.raw`\mathrm{AEC}_{xy}=\operatorname{corr}\!\left(|\tilde x(t)|,\;|\tilde y_{\perp x}(t)|\right),\quad \tilde y_{\perp x}=\Im\!\left\{\tilde y\,\tilde x^{*}/|\tilde x|\right\}`,
    typ: String.raw`"AEC"_(x y) = "corr"(abs(tilde(x)(t)), abs(tilde(y)_(perp x)(t))), quad tilde(y)_(perp x) = Im{tilde(y) tilde(x)^* \/ abs(tilde(x))}` },
  graph: { label: 'Graph metrics',
    tex: String.raw`E_{\mathrm{glob}}=\frac{1}{N(N-1)}\sum_{i\neq j}\frac{1}{d_{ij}},\qquad Q=\frac{1}{2m}\sum_{ij}\Big(A_{ij}-\frac{k_ik_j}{2m}\Big)\delta(c_i,c_j)`,
    typ: String.raw`E_"glob" = 1/(N(N-1)) sum_(i != j) 1/d_(i j), quad Q = 1/(2m) sum_(i j) (A_(i j) - (k_i k_j)/(2m)) delta(c_i, c_j)` },
};

export function tex(s, display = false) {
  if (window.katex) {
    try { return window.katex.renderToString(s, { displayMode: display, throwOnError: false, output: 'html' }); } catch (e) { /* fall through */ }
  }
  return `<code>${s}</code>`;
}

/** Replace $...$ and $$...$$ in the text of matching elements with KaTeX. */
export function typeset(root = document.body) {
  if (!window.katex) return;
  root.querySelectorAll('[data-tex]').forEach(el => { el.innerHTML = tex(el.dataset.tex, el.hasAttribute('data-display')); });
  root.querySelectorAll('[data-formula]').forEach(el => {
    const f = FORMULAS[el.dataset.formula]; if (!f) return;
    el.innerHTML = `<div class="fx-label">${f.label}</div><div class="fx-math">${tex(f.tex, true)}</div>`;
  });
}
