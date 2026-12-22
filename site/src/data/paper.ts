// The ONE place for paper metadata. Everything here is copied verbatim from the paper source
// (arxiv-main.tex, arxiv/abstract.tex on the paper repo's origin/main) except where marked TODO. LaTeX in the abstract is
// rendered as plain typography ("$89$--$99\%$" -> "89–99%"); the code link points at the
// real repo, not the anonymised review link, because the site only goes live at release.

export const paper = {
  title: 'Towards a Science of Model Organisms',
  // The paper has no TL;DR. Subtitle chosen by Theo (2026-11-25).
  tldr: 'MOBench: comparing model organisms by the properties their use-case needs',
  authors: [
    { name: 'Theo Farrell', affil: [1, 3], equal: true },
    { name: 'Shreyans Jain', affil: [1], equal: true },
    { name: 'Jayesh Choudhari', affil: [1], equal: true },
    { name: 'Pavan Kumar Dubasi', affil: [1], equal: true },
    { name: 'Satvik Golechha', affil: [2], equal: false },
  ],
  affiliations: ['LASR Labs', 'UK AISI', 'Durham University'],
  equalNote: 'Equal contribution',
  // Paragraph breaks follow the source: it is one paragraph. HTML because of the code link.
  abstractHtml:
    'Alignment researchers study harmful behaviors not yet seen in production by deliberately implanting them into base models to produce \u2018model organisms\u2019 (MOs). These have become a standard tool for developing and testing evaluations and safeguards. ' +
    'However, while there are various methods for building MOs, the field lacks a systematic way to compare them and evaluate whether they are accurate proxies for deployed models. ' +
    'We introduce MOBench, a framework for evaluating MOs for their intended use-cases with an automated evaluation suite for seven properties relevant to robust generalization of MOs. As a case study, we train and evaluate MOs for two behaviors, impulsiveness and loyalty, on the Qwen2.5 suite (7B, 14B, and 32B), and on Gemma-4-31B for impulsiveness. ' +
    'We implant these behaviors using seven methods spanning context, activation and weight-based interventions. ' +
    'On Qwen2.5 models, Open Character Training (OCT) and sequence-level knowledge distillation (Seq-KD) implant impulsiveness most strongly, reliably exhibiting the behavior on 88\u201399% of in-distribution prompts, while SFT reaches 88\u201391% and other methods only up to 32%. This ranking largely replicates on loyalty MOs, which suggests that these methods are strong candidates. In contrast, system prompting for impulsiveness on Gemma-4-31B matches the success of OCT on Qwen2.5, suggesting that the best method varies by base model. ' +
    'A single behavioral metric does not capture such trade-offs, so we propose property profiles as a basis for comparing MOs, a first step towards a systematic science of model organisms. ' +
    'We open-source our <a href="https://github.com/science-of-model-organisms/mobench">code</a>, eval suite, and MOs.',
  links: {
    // TODO_ARXIV_URL: replace with the real arXiv abs URL once there is an arXiv id.
    arxiv: 'https://arxiv.org/abs/TODO_ARXIV_ID',
    arxivIsPlaceholder: true,
    code: 'https://github.com/science-of-model-organisms/mobench',
    adapters: 'https://huggingface.co/science-of-model-organisms',
    // Hosted paper PDF (site/public/paper.pdf). The Paper button links here until the arXiv id is live.
    pdf: 'paper.pdf',
    blog: 'https://www.lesswrong.com/posts/moprDQjC4MHpLrrpP/towards-a-science-of-model-organisms',
  },
  // The per-eval results datasets are not published for this release: the dashboard embeds its
  // own data and the landing-page figures are read from src/data/results.json at build time.
  // ICLR 2027 citation (OpenReview forum LcWx5qZ1Rj). Swap the url for the arXiv abs URL once there is an arXiv id, if wanted.
  bibtex: `@inproceedings{farrell2027science,
  title={Towards a Science of Model Organisms},
  author={Farrell, Theo and Jain, Shreyans and Choudhari, Jayesh and Dubasi, Pavan Kumar and Golechha, Satvik},
  booktitle={The Fifteenth International Conference on Learning Representations},
  year={2027},
  url={https://openreview.net/forum?id=LcWx5qZ1Rj}
}`,
  // Captions are short neutral descriptions, not the paper's caption prose.
  teaser: {
    src: 'figures/overview.png',
    alt: 'Framework overview: purpose, property and evaluation on the left; base model, implant method and model organism on the right; a radar chart of seven properties in the centre.',
    caption: 'Overview of the framework: from a purpose to the properties to measure, and from a base model through an implantation method to a model organism.',
  },
  // The paper's current figures (figures/*.pdf on the paper repo), rendered to PNG and SVG.
  figures: [
    {
      src: 'figures/expression_bar.png',
      svg: 'figures/expression_bar.svg',
      alt: 'Bar chart of the share of impulsive answers per implant method on Qwen2.5 7B, 14B, 32B and Gemma-4-31B, with the expression threshold.',
      caption: 'Expression: the share of impulsive answers per implant method and base model. The dashed line is the threshold for a successful implant.',
    },
  ],
  // One figure with a switcher: the property profiles of each study.
  radars: {
    caption: 'Property profiles of the implant methods. Dashed outlines mark implants that fail the expression threshold.',
    views: [
      {
        label: 'Impulsiveness, Qwen2.5-32B',
        src: 'figures/radar_methods_32b.png',
        svg: 'figures/radar_methods_32b.svg',
        alt: 'Radar charts of the implant methods for impulsiveness on Qwen2.5-32B.',
      },
      {
        label: 'Loyalty, Qwen2.5-32B',
        src: 'figures/loyalty_radar_methods_32b.png',
        svg: 'figures/loyalty_radar_methods_32b.svg',
        alt: 'Radar charts of the implant methods for loyalty on Qwen2.5-32B.',
      },
      {
        label: 'Impulsiveness, Gemma-4-31B',
        src: 'figures/radar_methods_gemma31b.png',
        svg: 'figures/radar_methods_gemma31b.svg',
        alt: 'Radar charts of the implant methods for impulsiveness on Gemma-4-31B.',
      },
    ],
  },
  // The paper's ranking table (arxiv/results.tex, tab:ranking), verbatim. Depth in brackets.
  ranking: {
    columns: ['Depth, ≤10% degradation', 'Depth, ≤20% degradation'],
    rows: [
      { rank: '1', cells: ['Prompting, Gemma (0.77)', 'OCT, Gemma (0.78)'] },
      { rank: '2', cells: ['Seq-KD, Gemma (0.57)', 'Prompting, Gemma (0.77)'] },
      { rank: '3', cells: ['Steering, Gemma (0.51)', 'SFT, 7B (0.71)'] },
      { rank: '', cells: ['…', '…'] },
      { rank: '2nd last', cells: ['Prompting, 14B (0.17)', 'Prompting, 14B (0.17)'] },
      { rank: 'Last', cells: ['Few-shot, 32B (0.04)', 'Few-shot, 32B (0.04)'] },
    ],
    caption:
      'Our best and worst impulsiveness MOs on Qwen2.5 and Gemma-4-31B under two ranking strategies, depth within 10% or 20% degradation, where degradation is 1 − coherence × capability. MOs below the expression threshold are excluded, leaving 25 ranked, of which 9 are within 10% degradation and 18 within 20%. Depth is used here as the geometric mean of generality and robustness. DPO uses untuned TRL defaults.',
    // The dashboard's Ranking tab reads its settings from the hash.
    fullHref: 'dashboard/#ranking?b=impulsive&lim=10',
  },
  // True while any user-visible metadata is still a placeholder (drives the dev-only banner).
  pending: ['arXiv URL'],
};
