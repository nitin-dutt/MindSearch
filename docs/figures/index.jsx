// MindSearch results table, rendered as one still image with Remotion (docs/figures/render.sh).
// The numbers come from results.json, where each row names the result files it was read from.
import React from 'react';
import {AbsoluteFill, registerRoot, Still} from 'remotion';
import data from './results.json';

const W = 1400;
const H = 720;
const C = {
  bg: '#0f172a', card: '#162033', line: '#24324a', text: '#e5edf7', dim: '#94a3b8',
  better: '#34d399', same: '#fbbf24', head: '#cbd5e1',
};
const font = '"Segoe UI", "Helvetica Neue", Arial, sans-serif';

const Cell = ({children, w, align = 'left', style}) => (
  <div style={{width: w, textAlign: align, padding: '0 10px', boxSizing: 'border-box', ...style}}>{children}</div>
);

const Table = ({block, widths}) => (
  <div style={{background: C.card, borderRadius: 14, padding: '18px 14px 10px', border: `1px solid ${C.line}`}}>
    <div style={{color: C.text, fontSize: 25, fontWeight: 700, padding: '0 10px 12px'}}>{block.heading}</div>
    <div style={{display: 'flex', color: C.dim, fontSize: 17, fontWeight: 600, paddingBottom: 8, borderBottom: `1px solid ${C.line}`}}>
      {block.columns.map((c, i) => (
        <Cell key={i} w={widths[i]} align={i === 0 ? 'left' : 'right'}>{c}</Cell>
      ))}
    </div>
    {block.rows.map((r, i) => {
      const tone = r.verdict === 'better' ? C.better : C.same;
      return (
        <div key={i} style={{display: 'flex', alignItems: 'center', minHeight: 52, borderBottom: i < block.rows.length - 1 ? `1px solid ${C.line}` : 'none'}}>
          <Cell w={widths[0]} style={{color: C.head, fontSize: 19}}>{r.label}</Cell>
          <Cell w={widths[1]} align="right" style={{color: C.dim, fontSize: 21}}>{r.before}</Cell>
          <Cell w={widths[2]} align="right" style={{color: tone, fontSize: 23, fontWeight: 700}}>{r.now}</Cell>
          {widths[3] && <Cell w={widths[3]} align="right" style={{color: r.verdict === 'better' ? C.dim : C.same, fontSize: 16}}>{r.change}</Cell>}
        </div>
      );
    })}
  </div>
);

const Results = () => (
  <AbsoluteFill style={{background: C.bg, fontFamily: font, padding: '34px 40px', boxSizing: 'border-box'}}>
    <div style={{color: C.text, fontSize: 36, fontWeight: 800}}>{data.title}</div>
    <div style={{color: C.dim, fontSize: 18, marginTop: 6, marginBottom: 22}}>{data.subtitle}</div>
    <div style={{display: 'flex', gap: 24}}>
      <div style={{width: 760}}><Table block={data.quality} widths={[352, 86, 96, 206]} /></div>
      <div style={{width: 536}}><Table block={data.speed} widths={[316, 96, 96]} /></div>
    </div>
    <div style={{display: 'flex', gap: 22, marginTop: 18, color: C.dim, fontSize: 16, alignItems: 'center'}}>
      <span><span style={{color: C.better, fontWeight: 700}}>green</span> = better</span>
      <span><span style={{color: C.same, fontWeight: 700}}>amber</span> = within noise</span>
    </div>
    <div style={{color: C.dim, fontSize: 15, marginTop: 10, lineHeight: 1.45}}>{data.footnote}</div>
    <div style={{color: C.dim, fontSize: 15, marginTop: 4, lineHeight: 1.45}}>{data.footer}</div>
  </AbsoluteFill>
);

const Root = () => <Still id="Results" component={Results} width={W} height={H} />;

registerRoot(Root);
