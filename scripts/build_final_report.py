#!/usr/bin/env python3
"""Build final academic report and presentation data from completed final runs.

The final report is a distinct artifact from the midterm. Default execution
requires all 36 main fits, 15 supplementary fits, external scores and completed
analysis. A preview flag is reserved for explicitly provisional layout review.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from build_report import render,number,comma

TITLE='Interaction-Aware Vehicle Position Reconstruction and Trajectory Forecasting under Missing Observations'
MODELS=['cv','ca','target_gru','target_map_gru','equal_gru','distance_gru','learned_gru','transformer','scene_attention',
        'tcn_scene','graph_attention','latent_attention','conditional_vae','trajectory_diffusion']
LABELS={'cv':'Constant velocity','ca':'Constant acceleration','target_gru':'Target GRU','target_map_gru':'Target + map GRU',
 'equal_gru':'Equal GRU','distance_gru':'Distance GRU','learned_gru':'Learned GRU','transformer':'Hybrid transformer',
 'scene_attention':'Scene attention','tcn_scene':'Causal TCN','graph_attention':'Graph attention','latent_attention':'Latent attention',
 'conditional_vae':'Conditional VAE','trajectory_diffusion':'Trajectory diffusion'}
REFS=[
 ('[1] S. Ettinger et al. Large Scale Interactive Motion Forecasting for Autonomous Driving: The Waymo Open Motion Dataset. ICCV, 2021.','https://arxiv.org/abs/2104.10133'),
 ('[2] A. Vemula, K. Muelling, and J. Oh. Social Attention: Modeling Attention in Human Crowds. ICRA, 2018, pp. 4601-4607.','https://arxiv.org/abs/1710.04689'),
 ('[3] Y. Yuan, X. Weng, Y. Ou, and K. M. Kitani. AgentFormer: Agent-Aware Transformers for Socio-Temporal Multi-Agent Forecasting. ICCV, 2021, pp. 9813-9823.','https://arxiv.org/abs/2103.14023'),
 ('[4] B. Lange, J. Li, and M. J. Kochenderfer. Scene Informer: Anchor-based Occlusion Inference and Trajectory Prediction in Partially Observable Environments. ICRA, 2024.','https://arxiv.org/abs/2309.13893'),
 ('[5] H. Liao, C. Wang, Z. Li, Y. Li, B. Wang, G. Li, and C. Xu. Physics-Informed Trajectory Prediction for Autonomous Driving under Missing Observation. IJCAI, 2024, pp. 6841-6849.','https://doi.org/10.24963/ijcai.2024/756'),
 ('[6] N. Nayakanti, R. Al-Rfou, A. Zhou, K. Goel, K. S. Refaat, and B. Sapp. Wayformer: Motion Forecasting via Simple & Efficient Attention Networks. arXiv:2207.05844, 2022.','https://arxiv.org/abs/2207.05844'),
 ('[7] M. Krueger, P. Palmer, C. Diehl, T. Osterburg, and T. Bertram. Recognition Beyond Perception: Environmental Model Completion by Reasoning for Occluded Vehicles. IEEE RA-L 7(4), 2022, pp. 10999-11006.','https://doi.org/10.1109/LRA.2022.3196459'),
 ('[8] S. Bai, J. Z. Kolter, and V. Koltun. An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling. arXiv:1803.01271, 2018.','https://arxiv.org/abs/1803.01271'),
 ('[9] P. Velickovic, G. Cucurull, A. Casanova, A. Romero, P. Lio, and Y. Bengio. Graph Attention Networks. ICLR, 2018.','https://arxiv.org/abs/1710.10903'),
 ('[10] A. Jaegle, F. Gimeno, A. Brock, O. Vinyals, A. Zisserman, and J. Carreira. Perceiver: General Perception with Iterative Attention. ICML, PMLR 139, 2021, pp. 4651-4664.','https://proceedings.mlr.press/v139/jaegle21a.html'),
 ('[11] K. Sohn, X. Yan, and H. Lee. Learning Structured Output Representation using Deep Conditional Generative Models. NeurIPS 28, 2015.','https://papers.nips.cc/paper/2015/file/8d55a249e6baa5c06772297520da2051-Paper.pdf'),
 ('[12] J. Ho, A. Jain, and P. Abbeel. Denoising Diffusion Probabilistic Models. NeurIPS 33, 2020.','https://arxiv.org/abs/2006.11239'),
 ('[13] J. Song, C. Meng, and S. Ermon. Denoising Diffusion Implicit Models. ICLR, 2021.','https://arxiv.org/abs/2010.02502'),
 ('[14] A. Q. Nichol and P. Dhariwal. Improved Denoising Diffusion Probabilistic Models. ICML, PMLR 139, 2021, pp. 8162-8171.','https://proceedings.mlr.press/v139/nichol21a.html'),
]

def load(path):return json.loads(Path(path).read_text()) if Path(path).exists() else {}
def normalized_runtime(document):
 if not document:return []
 hardware=document.get('hardware',{})if isinstance(document,dict)else{}
 rows=document.get('rows',document.get('methods',[]))if isinstance(document,dict)else document
 return [dict(row,
   parameters_connected_to_training_loss=row.get('parameters_connected_to_training_loss',row.get('parameters_connected_to_training_objective')),
   milliseconds_per_batch=row.get('milliseconds_per_batch',row.get('batch_ms_median')),
   device=row.get('device',hardware.get('device','CPU')),
   threads=row.get('threads',hardware.get('torch_intraop_threads')),
   warmups=row.get('warmups',row.get('warmup_calls')),
   repeats=row.get('repeats',row.get('timed_calls')))for row in rows]
def get(summary,model,gap,key,section='by_gap',**match):
 for row in summary.get(section,[]):
  if row['model']==model and row['gap_seconds']==gap and all(row.get(k)==v for k,v in match.items()):return row.get(key)
 return None
def sd(summary,model,gap,key):
 values=[r[key] for r in summary.get('by_seed_gap',[]) if r['model']==model and r['gap_seconds']==gap and r.get(key)is not None]
 return statistics.stdev(values) if len(values)>1 else None
def signed(v):return f'{float(v):+.4f}' if v is not None else 'pending'
def primary_text(summary):
 c=summary.get('primary_paired_contrast')
 if not c:return 'Final external primary comparison is pending completed evaluation.'
 lo,hi=c['ci95'];direction='favors distance weighting' if lo>0 else 'favors learned weighting' if hi<0 else 'does not resolve a clear direction'
 return f"The prespecified learned-minus-distance GRU endpoint contrast at the 1 s gap is {signed(c['difference'])} m, with 95% source-group bootstrap interval [{signed(lo)}, {signed(hi)}] m over {comma(c.get('source_group_clusters'))} groups. The interval {direction} on this external subset, conditional on the fitted seeds."
def finished(summary):
 if len(summary.get('runs',[]))!=36:return False
 for model in MODELS:
  if len([r for r in summary.get('by_gap',[]) if r['model']==model])!=4:return False
  if model not in ('cv','ca') and {r['seed'] for r in summary.get('runs',[]) if r['model']==model}!={0,1,2}:return False
 return True

def plot_results(summary,path):
 fig,axes=plt.subplots(1,2,figsize=(10.6,3.8),layout='constrained')
 selected=['cv','distance_gru','learned_gru','scene_attention','tcn_scene','conditional_vae','trajectory_diffusion']
 palette=['#748795','#9462a6','#db9c42','#195f7b','#3d9b82','#bb5370','#6c7f41']
 for name,color in zip(selected,palette):
  for ax,key in zip(axes,['gap_end_error','ade_point']):
   gaps=[.5,1,2] if key=='gap_end_error' else[0,.5,1,2]
   values=[get(summary,name,g,key) for g in gaps]
   if all(v is not None for v in values):ax.plot(gaps,values,marker='o',ms=3,lw=1.6,color=color,label=LABELS[name])
 for ax,title in zip(axes,['Missing-interval endpoint position error','Future point-forecast ADE']):
  ax.set(title=title,xlabel='Target observation gap (s)',ylabel='Error (m)',xticks=[0,.5,1,2]);ax.set_title(title,fontsize=12);ax.xaxis.label.set_size(12);ax.yaxis.label.set_size(12);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.tick_params(labelsize=12)
 handles,labels=axes[1].get_legend_handles_labels()
 if handles:fig.legend(handles,labels,ncol=4,loc='lower center',bbox_to_anchor=(.5,-.22),frameon=False,fontsize=12)
 path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=190,bbox_inches='tight');plt.close(fig)

def plot_weights(diagnostic,path):
 cases=[case for case in diagnostic.get('cases',[])if case.get('prediction',{}).get('neighbor_attention')]
 if not cases:return False
 fig,axes=plt.subplots(2,len(cases),figsize=(10.6,4.7),height_ratios=[3,1.25],squeeze=False,layout='constrained')
 for column,case in enumerate(cases):
  prediction=case['prediction'];start=prediction['anchor_index']+1
  weights=np.asarray(prediction['neighbor_attention'],dtype=float)[start:41].T
  times=np.asarray(prediction['reconstruction_times'],dtype=float)
  axis=axes[0,column]
  image=axis.imshow(weights,aspect='auto',vmin=0,vmax=1,cmap='Blues',origin='lower')
  axis.set(title=case['role'],ylabel='Fixed candidate slot',yticks=np.arange(weights.shape[0]),xticks=[])
  fig.colorbar(image,ax=axis,label='Conditional neighbor-slot weight',fraction=.045,pad=.025)
  mass=np.asarray(prediction.get('neighbor_attention_mass',[]),dtype=float)
  axes[1,column].plot(times,mass[start:41],marker='o',ms=3,color='#195f7b')
  axes[1,column].set(xlabel='Time since last target observation (s)',ylabel='Raw neighbor mass',ylim=(0,1))
  axes[1,column].grid(axis='y',alpha=.2)
  axes[1,column].spines[['top','right']].set_visible(False)
  for ax in axes[:,column]:
   ax.tick_params(labelsize=12);ax.xaxis.label.set_size(12);ax.yaxis.label.set_size(12);ax.title.set_size(13)
  colorbar=fig.axes[-1];colorbar.tick_params(labelsize=12);colorbar.yaxis.label.set_size(12)
 fig.suptitle('Changing query attention during the 1 s missing interval',fontsize=12)
 path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=190,bbox_inches='tight');plt.close(fig)
 return True

def plot_report_cases(diagnostic,path):
 cases=diagnostic.get('cases',[])
 if not cases:return False
 fig,axes=plt.subplots(2,len(cases),figsize=(10.6,6.3),squeeze=False,sharex='col',layout='constrained')
 for column,case in enumerate(cases):
  prediction=case['prediction'];observed=np.asarray(prediction['observed_states']);anchor=observed[-1]
  observed_times=np.asarray(prediction['observed_times']);gap=np.asarray(prediction['reconstruction']);gap_times=np.asarray(prediction['reconstruction_times']);future_times=np.asarray(prediction['future_times'])
  time=np.r_[gap_times,future_times];baseline=anchor[:2]+time[:,None]*anchor[2:4]
  truth=np.concatenate((prediction['truth_reconstruction'],prediction['truth_future']))
  for coordinate,axis in enumerate(axes[:,column]):
   axis.axvspan(0,gap_times[-1],color='#f7e9d5',alpha=.5)
   for index,trajectory in enumerate(prediction['trajectories']):axis.plot(future_times,np.asarray(trajectory)[:,coordinate],color='#a4bdd8',lw=.9,alpha=.65,label='Six modes'if index==0 else None)
   axis.plot(observed_times,observed[:,coordinate],color='#37638d',lw=2,label='Observed target')
   axis.plot(np.r_[0,gap_times],np.r_[anchor[coordinate],gap[:,coordinate]],color='#dc8d2d',lw=2,label='Reconstruction')
   axis.plot(future_times,np.asarray(prediction['point_trajectory'])[:,coordinate],color='#195f7b',lw=2,label='Point forecast')
   axis.plot(time,baseline[:,coordinate],color='#8e6d58',lw=1.8,ls='--',label='Constant velocity')
   axis.plot(time,truth[:,coordinate],color='#253038',lw=1.7,ls=':',label='Held-out annotation')
   axis.axvline(gap_times[-1],color='#89969d',lw=.7)
   axis.set(ylabel=f"Local {'x'if coordinate==0 else'y'} (m)",xlim=(observed_times[0],future_times[-1]))
   axis.grid(alpha=.15);axis.spines[['top','right']].set_visible(False);axis.tick_params(labelsize=12);axis.yaxis.label.set_size(13)
  axes[0,column].set_title(case['role']+f"\nGap end: model {prediction['metrics']['gap_end_error']:.2f} m; CV {case['constant_velocity_metrics']['gap_end_error']:.2f} m",fontsize=13)
  axes[1,column].set_xlabel('Time from last observation (s)',fontsize=13)
 handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='lower center',bbox_to_anchor=(.5,-.12),fontsize=12,frameon=False)
 path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=190,bbox_inches='tight');plt.close(fig)
 return True

def plot_slide_cases(diagnostic,path):
 cases=diagnostic.get('cases',[])
 if not cases:return False
 fig,axes=plt.subplots(1,len(cases),figsize=(10.6,3.25),squeeze=False,layout='constrained')
 for axis,case in zip(axes[0],cases):
  prediction=case['prediction'];gap=np.asarray(prediction['reconstruction']);future=np.asarray(prediction['point_trajectory'])
  truth=np.concatenate((prediction['truth_reconstruction'],prediction['truth_future']))
  estimated=np.concatenate((gap,future));time=np.r_[prediction['reconstruction_times'],prediction['future_times']]
  observed=np.asarray(prediction['observed_states']);anchor=observed[-1]
  baseline=anchor[:2]+time[:,None]*anchor[2:4]
  axis.axvspan(0,time[len(gap)-1],color='#f7e9d5',alpha=.6)
  axis.plot(time,np.linalg.norm(estimated-truth,axis=-1),color='#195f7b',lw=2,label='Scene attention point')
  axis.plot(time,np.linalg.norm(baseline-truth,axis=-1),color='#8e6d58',lw=2,ls='--',label='Constant velocity')
  axis.axvline(time[len(gap)-1],color='#6c7b83',lw=.8)
  axis.set(title=case['role'],xlabel='Time since last target observation (s)',ylabel='Position error (m)',xlim=(0,4),ylim=(0,None))
  axis.grid(axis='y',alpha=.2);axis.spines[['top','right']].set_visible(False)
 handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=2,loc='lower center',bbox_to_anchor=(.5,-.13),frameon=False,fontsize=11)
 path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=180,bbox_inches='tight');plt.close(fig)
 return True

def create_pages(ctx):
 s,mf,me=ctx['summary'],ctx['fit_manifest'],ctx['external_manifest'];pages=[]
 def page(title):p=[('h1',title)];pages.append(p);return p
 def p(out,text):out.append(('p',text))
 def h(out,text):out.append(('h2',text))
 def n(out,text):out.append(('note',text))
 def t(out,head,rows,widths=None):out.append(('table',head,rows,widths))
 def eq(out,text):out.append(('formula',text))
 cap=mf.get('neighbor_cap',8);maps=mf.get('map_point_cap',32)
 a=page('Abstract and research question');a.insert(0,('cover',TITLE));a.insert(1,('subtitle','IS 755 Advanced Artificial Intelligence | Team Vision | Vamsi and Sriman'));a.insert(2,('subtitle','Final research project | Completed experiment report | November 2026'))
 if not ctx['complete']:n(a,'PROVISIONAL LAYOUT PREVIEW. Final fits and external results are incomplete. This is not a release artifact.')
 p(a,f"This project evaluates fourteen compact forecasting variants on a known-target missing-observation task. It uses {comma(mf.get('selected_targets'))} fit/tune vehicle target instances from new approximately 20 s source records and {comma(me.get('selected_targets'))} target instances in a separately reserved official-validation sample. Four target gaps share one later cutoff and a three-second forecast horizon. Twelve neural variants each receive three fitted seeds. Five validation-selected context settings add fifteen fits, giving 51 fitted runs; constant velocity and constant acceleration require no fitting.")
 p(a,primary_text(s))
 p(a,"The additional encoder and generative families are exploratory comparisons. The study separates selected-path accuracy from six-sample oracle coverage, examines moving and inverse-inclusion-weighted populations, and reports context sensitivity, source dependence, computation, and negative results. It contributes a reproducible applied comparison rather than a new attention algorithm or an exact reproduction of a published driving system.")
 h(a,'Significance and problem statement')
 p(a,"When a previously tracked vehicle becomes unobserved, maintaining its last velocity can miss braking or turning. Neighbor motion and static lane geometry may help, but nearby agents can also provide irrelevant or misleading cues. The research question is whether dynamically learned interaction improves position reconstruction beyond fixed weighting, and how distinct temporal, relational, latent-attention, and generative mechanisms behave under the same task and bounded compute protocol.")
 n(a,'Scope: masks remove otherwise valid target annotations. Contemporary neighbor annotations remain available. The experiment does not certify physical occlusion, online sensor availability, unknown-agent discovery, full-state recovery, or deployment safety.')

 a=page('Related work and study positioning')
 t(a,['Prior work','Established mechanism and connection'],[
 ['Motion data [1]','WOMD provides interactive agent trajectories and road maps. Our later cutoff, target selection, and three-second horizon differ from the official challenge.'],
 ['Social Attention [2]','Learned social relevance beyond proximity is established. The primary GRU ablation tests its predictive value in this particular missing-annotation protocol.'],
 ['AgentFormer / Scene Informer [3,4]','Agent-aware social-temporal modeling and transformer-based partial-observability forecasting motivate the attention comparisons. Occupancy inference and the original latent-intent machinery are outside our implementation.'],
 ['Missing observations [5,7]','Physics-informed reconstruction and environmental-model completion precede this project. Contiguous terminal masking is a task specification, not evidence of algorithmic novelty.'],
 ['Wayformer [6]','Attention fusion of motion and map inputs motivates scene attention. Our compact implementation does not reproduce its architecture or leaderboard training.'],
 ['TCN / GAT / Perceiver [8-10]','Dilated causal convolution, attention-based graph messages, and learned latent compression motivate three distinct compact encoder families.'],
 ['Conditional generation [11-14]','Conditional Gaussian latent variables and residual-trajectory denoising motivate the CVAE and diffusion heads. Their source papers establish mechanisms rather than comparative performance on this task.'],
 ],[.30,.70])
 h(a,'Contribution boundary')
 p(a,"The completed deliverable is a protocol, audited data processing, implemented model families, checkpointed fitting, separately evaluated external predictions, statistical and diagnostic analysis, and a report/presentation tied to saved measurements. No claim of state-of-the-art performance, calibrated uncertainty, causal neighbor attribution, or exhaustive novelty search is made. A method that performs poorly remains part of the result.")
 n(a,"Full bibliography appears on the final page. Krueger et al.'s authors, title, venue, and year are supported by the authors' university publication record; unavailable publisher full text limits architecture-specific comparisons.")

 a=page('Data, acquisition, and cohort selection')
 cache=ctx.get('cache',{});p(a,f"The local registered cache contains {comma(cache.get('files'))} files, {number(cache.get('gib'),3)} GiB and {comma(cache.get('records'))} serialized records at verification time. Serialized records include overlapping task windows and must not be counted as independent source events. The final fit/tune cohort uses source shards 00004-00019, separate from the inspected development pilot; the external sample uses a reserved official validation file.")
 t(a,['Partition','Parsed records','Contributing groups','Target instances','Target/mask pairs'],[
 ['Training',comma(mf.get('source_records_by_split',{}).get('train')),comma(mf.get('groups_by_split',{}).get('train')),comma(mf.get('targets_by_split',{}).get('train')),comma(mf.get('examples_by_split',{}).get('train'))],
 ['Validation',comma(mf.get('source_records_by_split',{}).get('val')),comma(mf.get('groups_by_split',{}).get('val')),comma(mf.get('targets_by_split',{}).get('val')),comma(mf.get('examples_by_split',{}).get('val'))],
 ['External test',comma(me.get('retained_valid_source_records')),comma(me.get('contributing_source_groups')),comma(me.get('selected_targets')),comma(me.get('examples'))],
 ],[.18,.19,.23,.18,.22])
 n(a,'Target counts denote distinct (scenario ID, track ID) instances, not proven globally unique physical vehicles. Accepted overlapping external windows remain in the same source group.')
 p(a,"Eligibility requires a non-recording vehicle with valid labels throughout indices 0-70. At most two eligible vehicles per source are selected using an ID hash, without future-motion ranking. All four masks from a target and all selected targets from a source stay together. New 20 s sources use a frozen hash-based 80/20 fit/validation assignment. External labels determine cohort eligibility and evaluation only; they do not supply model features or neighbor/map selection.")
 h(a,'Sampling changes the population')
 fitspd=mf.get('selected_speed_at_observed_index20',{});extspd=me.get('selected_speed_at_observed_index20',{})
 p(a,f"At the shared observed index 20, {comma(fitspd.get('moving_at_least1mps'))}/{comma(mf.get('selected_targets'))} fit/tune vehicles and {comma(extspd.get('moving_at_least1mps'))}/{comma(me.get('selected_targets'))} external vehicles move at least 1 m/s. The all-eligible populations contain {comma(mf.get('all_eligible_targets'))} and {comma(me.get('all_eligible_targets'))} vehicles respectively. A two-per-source cap weights traffic scenes differently from uniform sampling of all vehicles, and the complete-label rule preferentially retains stable tracks.")
 if mf.get('all_eligible_targets') and me.get('all_eligible_targets'):
  proportions=[]
  for manifest in[mf,me]:
   raw=manifest['all_eligible_speed_at_observed_index20']['moving_at_least1mps']/manifest['all_eligible_targets']
   selected=manifest['selected_speed_at_observed_index20']['moving_at_least1mps']/manifest['selected_targets']
   proportions.append((100*raw,100*selected))
  p(a,f"The moving fraction changes from {proportions[0][0]:.1f}% among all eligible fit/tune vehicles to {proportions[0][1]:.1f}% among selected target instances; external fractions are {proportions[1][0]:.1f}% and {proportions[1][1]:.1f}%. Thus scene balancing materially changes the evaluated mix even without motion-priority selection.")
 p(a,"The main estimand is the selected-target cohort. Inverse-inclusion sensitivity assigns each retained vehicle its source's eligible-count divided by selected-count. This addresses within-source target subsampling, not convenience-shard selection, invalid-label exclusion, or residual source dependence. Moving strata use speed at index 20 so membership is the same across all four gap settings.")
 n(a,f"Integrity: source file hashes, object generations, MD5 where available, and TFRecord length/payload CRC32C are retained. {len(mf.get('excluded_malformed_records',[]))} malformed fit/tune source records were excluded for track/timestamp-length mismatch; no alignment was guessed.")

 a=page('Source dependence and information boundaries')
 overlap=ctx.get('overlap',{})
 p(a,f"The overlap audit screened {comma(overlap.get('records_screened'))} final-cohort records and found {comma(overlap.get('components_with_multiple_records'))} connected component with multiple records. The accepted pair lies inside the external partition and shares moving trajectories at a 50-state offset. Those windows are grouped for uncertainty analysis. No cross-partition overlap was detected by this audit; a nonmatch does not establish statistical independence.")
 t(a,['Audit element','Implementation and limitation'],[
 ['Fingerprints','Sample up to twelve ID-hash-selected moving tracks per record. Quantize positions/velocities to 0.01 and match shared track IDs at a common offset with multi-track corroboration.'],
 ['Grouping','Connected components of accepted matches define conservative source groups. Cross-split accepted components are quarantined before external errors are examined.'],
 ['Failure modes','Stationary scenes, changed IDs, coordinate origins, label revisions, sparse tracks, or hash sampling can hide overlap. Different scenario IDs and shard files do not prove independence.'],
 ['Development separation','The inspected first-four-shard pilot remains development evidence. Final fitting uses new source shards and a separate fit/tune partition. Code/configuration/checkpoint hashes document the freeze before external scoring.'],
 ],[.27,.73])
 h(a,'Permitted information at reconstruction step t')
 p(a,"Inputs consist of the observed target prefix, static lane geometry, available neighbor states through t, and earlier estimates. The target's later position, velocity, and heading are zeroed. Candidate neighbor IDs, map selection, and coordinate frames use the last observed target state. Prefix-only temporal representations and per-step scene encoding prevent later neighbor evidence from flowing backward into earlier reconstruction steps. No neighbor state after index 40 enters forecasting.")
 pilot=ctx.get('pilot',{}).get('primary_paired_contrast')
 if pilot:p(a,f"The previously inspected development pilot favored distance weighting: learned-minus-distance endpoint error was {signed(pilot['difference'])} m with interval [{signed(pilot['ci95'][0])}, {signed(pilot['ci95'][1])}] m across 39 pilot source groups. That result remains separate in the midterm artifact. The final suite uses fresh fit/tune sources and the reserved external cohort rather than treating the development pilot as untouched confirmation.")
 n(a,"The official validation record's index-10 challenge boundary is not this study's cutoff. Here index 40 intentionally permits later observed annotations and forecasts indices 41-70. External results therefore do not constitute official WOMD leaderboard scores.")

 a=page('Task protocol and causal preprocessing')
 t(a,['Gap','Observed target indices','Hidden indices','Forecast labels'],[['0 s','20-40','None','41-70'],['0.5 s','15-35','36-40','41-70'],['1 s','10-30','31-40','41-70'],['2 s','0-20','21-40','41-70']],[.15,.31,.25,.29])
 p(a,"All ranges are inclusive and zero-based. Twenty-one observations span approximately two seconds. Actual record timestamps drive elapsed time. A larger gap shifts the entire observed history earlier, so cross-gap comparisons change history content as well as staleness. Every method receives the same target/mask pair within a gap.")
 p(a,f"The target coordinate frame uses its last observed center and heading. The primary input cap is {cap} nearest other tracks within 50 m, valid at that target observation; IDs stay frozen across the gap. Per-step validity removes currently unavailable agents. Static context contains {maps} nearest lane-centerline positions and tangent directions. A conservative frozen candidate set excludes newly appearing tracks rather than leaking their later existence.")
 eq(a,'agent_state = [local_x, local_y, local_vx, local_vy, sin(local_heading), cos(local_heading)]')
 p(a,"Validity masks and actual timestamps accompany those states. Lane tokens contain local x/y and a tangent direction. The project uses vector tracks and lane centerlines; camera, LiDAR, traffic-signal and curated interaction labels are not model inputs.")
 h(a,'Physical rollout shared by the attention families')
 eq(a,'p_hat(t) = p_hat(t-1) + v_hat(t-1) dt + 0.5 a_hat(t) dt^2')
 eq(a,'v_hat(t) = v_hat(t-1) + a_hat(t) dt')
 p(a,"The learned acceleration depends on permitted context and the current estimated state. Position errors supervise missing-interval reconstruction. Heading stays at its last observation and is not a reconstructed output. The gap task is filtering/reconstruction because neighbor observations continue to arrive. The future decoder then predicts from the cutoff without future agent inputs.")
 h(a,'Boundary checks')
 p(a,"Behavioral tests change future labels, reconstruction labels, hidden target garbage, later neighbor values, neighbor order, masked context, and batch ordering. Earlier reconstructions must remain invariant to later evidence; generative predictions must remain invariant to held-out labels under the same sampling bank. Empty neighbors/maps remain finite, and actual timestamps affect the physical predictions.")
 n(a,"Annotation-validity flags do not label physical visibility. Offline auto-labels also do not reproduce causal online tracking. The controlled experiment measures robustness to imposed missing annotation intervals.")

 a=page('Physical and recurrent controls')
 t(a,['Method','Actual mechanism'],[
 ['Constant velocity','One path from the last observed position and annotated velocity using actual elapsed time. No training.'],
 ['Constant acceleration','One path; estimate unclipped acceleration by least-squares slope over the last five observed velocities and timestamps. No training.'],
 ['Target GRU','Pure target-history control removes neighbor and static map context.'],
 ['Target + map GRU','Retains map encoding while removing neighbors, separating map benefit from social context.'],
 ['Equal GRU','Uniform normalized weights over currently available candidates; the same recurrent encoder and decoder family as distance/learned controls.'],
 ['Distance GRU','Normalize 1/(1 + distance in metres), measured from the previous target estimate to current available neighbors.'],
 ['Learned GRU','Recompute a score from target hidden state, neighbor prefix hidden state, relative position, and relative velocity, then masked softmax and value aggregation.'],
 ['Hybrid transformer','Replace target-history encoding with a causal transformer, while retaining recurrent neighbor encoding and gap rollout. It is explicitly a hybrid.'],
 ],[.27,.73])
 h(a,'Primary mechanism contrast')
 eq(a,'e_ij(t) = MLP([h_i(t-1), h_j(t), relative_xy_ij(t), relative_vxy_ij(t)])')
 eq(a,'alpha_ij(t) = masked_softmax_j(e_ij(t));  c_i(t) = sum_j alpha_ij(t) value_j(t)')
 p(a,"Equal, distance, and learned GRU variants share input policy, parameter shapes, recurrent/decoder family, target estimates, masks, seeds, and fitting budget. The learned scorer adds active parameters, so even this controlled contrast contains the capacity needed to compute its weights. Observation age in the GRU scorer is implicit through recurrence rather than a separate scalar feature.")
 n(a,"The primary hypothesis concerns 1 s missing-interval endpoint error. Beating constant velocity alone would not establish a benefit of learned weighting over equal or distance weighting.")

 a=page('Advanced temporal, relational, and latent encoders')
 t(a,['Family','Distinct implemented mechanism','Interpretation'],[
 ['Scene attention','Prefix-only attention pooling of motion/time tokens; per-step scene transformer over target, neighbor, and lane tokens; target-state cross-attention query.','GRU-free context fusion. Recomputed scene tokens prevent upstream future mixing.'],
 ['Causal TCN [8]','Four depthwise-separable temporal residual blocks with kernel 3, dilations 1/2/4/8, pointwise channel mixing, and per-time channel LayerNorm; target-query scene fusion.','31-state receptive field covers the 21-state target history, but not every slot of the longest neighbor sequence.'],
 ['Graph attention [9]','Two directed multihead message-passing layers over target and valid neighbor nodes, with learned relative position/velocity edge bias and edge values; pooled map fusion.','Second-layer target readout includes neighbor-to-neighbor information. Final-layer weights are conditional source weights.'],
 ['Latent attention [10]','Eight learned latent queries compress target/neighbor/map tokens; a latent transformer processes the bottleneck; a target-state query reads the latents.','Perceiver-style adaptation. Logged input-compression weights are not final-output attribution.'],
 ],[.22,.46,.32])
 h(a,'Shared and differing components')
 p(a,"These deterministic advanced families retain physical gap rollout and six scored future paths with aligned decoder/head dimensions. Hidden width is shared, but total parameters, loss-connected parameters, computation, temporal receptive fields, and optimization difficulty differ. Family-level accuracy differences therefore do not identify a pure effect of attention, graph structure, or capacity.")
 h(a,'Attention is a predictive coefficient')
 p(a,"Where a model attends over target, neighbor, and map slots, the displayed neighbor weights renormalize only the neighbor slice. Raw neighbor-slot mass is reported separately. Scene self-attention and graph messages already mix evidence, so a large displayed slot weight is not proof that one raw vehicle causally caused the prediction. Neighbor-removal experiments measure predictive sensitivity and can introduce distribution shift.")
 n(a,"All models are compact implementations inspired by established mechanisms. They do not reproduce AgentFormer, Wayformer, Scene Informer, full Perceiver, MID, or MotionDiffuser.")

 a=page('Conditional generative forecast heads')
 p(a,"The CVAE and diffusion variants independently train the same causal scene-reconstructor architecture and forecast residuals relative to its physical continuation. They do not reuse frozen scene-attention weights. Residuals use a fixed 10 m scale. Original scored forecast heads remain allocated in each encoder but do not connect to the generative training objective; actual runtime includes those forward computations.")
 h(a,'Conditional variational autoencoder [11]')
 p(a,"A learned conditional diagonal-Gaussian prior p(z|c) and separate posterior q(z|c,r) use a 16-dimensional latent. Only the explicit supervised objective supplies future residual r to the posterior. Both log variances are clamped to [-6,3]. Prediction samples six z values from the learned prior and decodes each with permitted context. Ordinary forward remains label-free even in module training mode.")
 eq(a,'L_CVAE = L_gap(m^2) + mean_60coords((decoded_normalized_r - r)^2)')
 eq(a,'         + beta(epoch) mean_16latents(KL(q(z|c,r) || p(z|c)))')
 eq(a,'beta(epoch) = 0.01 min(epoch/5, 1)')
 p(a,"This is a weighted beta-CVAE surrogate with an auxiliary position loss, not an exact calibrated likelihood. Nonzero KL or diverse samples do not by themselves establish useful uncertainty. Training logs retain KL, normalized future MSE, beta, and gap MSE.")
 h(a,'Residual-trajectory diffusion [12-14]')
 p(a,"The diffusion head uses a context/time-conditioned MLP to predict Gaussian noise added to the normalized 60-coordinate future residual. A frozen cosine cumulative-noise schedule has 32 levels and terminal signal below 0.001. Inference starts six residual samples from a per-example Gaussian bank and visits all 32 reverse levels with deterministic DDIM sampling, eta=0.")
 eq(a,'r_t = sqrt(alpha_bar_t) r_0 + sqrt(1-alpha_bar_t) epsilon')
 eq(a,'L_diffusion = L_gap(m^2) + mean((epsilon_hat(r_t,t,c) - epsilon)^2)')
 p(a,"Every estimated clean residual coordinate is clamped to [-8,8] normalized units, equivalent to +/-80 m around the physical baseline. This fixed numeric guard may truncate tails and bias sample coverage. It is not a physical constraint or an externally tuned threshold. No held-out future initializes or guides sampling.")
 n(a,"Six generative samples are unranked. Their arithmetic trajectory mean is the declared point forecast; the first fixed sample is separately labeled as selected/unranked. Equal compatibility logits are not estimated mode probabilities.")

 a=page('Frozen fitting and evaluation protocol')
 training=ctx.get('training',{});fits=training.get('fits',[]);cfg=ctx.get('config',{})
 p(a,f"The frozen main suite fits twelve neural variants with seeds 0/1/2, hidden width {cfg.get('hidden',48)}, Adam learning rate {cfg.get('learning_rate',.001)}, at most {cfg.get('epochs',18)} epochs, batch size {cfg.get('batch_size',128)}, and gradient clipping at norm 5. All 36 main fits and their checkpoint selection complete before a separate command opens external predictive errors. Checkpoints minimize validation point-ADE plus nonzero-gap endpoint error. The same seeds and nominal epoch budget do not imply equal runtime or optimal tuning.")
 t(a,['Metric','Exact semantics'],[
 ['Gap mean / endpoint error','Euclidean target position error over the missing interval / at its final step. Undefined for zero gap.'],
 ['Point ADE / FDE','Ranked deterministic heads: highest-logit path. CVAE/diffusion: mean of six fixed unranked samples. These different declared estimators are compared pragmatically.'],
 ['Selected ADE / FDE','Highest-logit deterministic path or the fixed first unranked generative sample. Unranked samples are never described as highest probability.'],
 ['minADE@K / minFDE@K','Oracle complete-path minima, independently minimized per metric. K=6 learned paths/samples; K=1 CV/CA. The minima can select different modes.'],
 ['Energy score','Finite discrete forecast energy using whole-trajectory Euclidean norm divided by sqrt(30), categorical masses for scored paths and equal masses for unranked samples. Lower is better; no calibration conclusion follows alone.'],
 ['Primary uncertainty','Paired learned-minus-distance GRU 1 s endpoint errors, fitted-seed average per target, then source-group bootstrap with 2,000 draws. Conditional on the retained cohort and those fits.'],
 ],[.25,.75])
 p(a,"Per-example sampling seeds hash the model, fit seed, scenario ID, target ID, gap, and sample stream. Validation and test banks stay fixed, preserving evaluation under row reordering and batching within float precision. Scores are not rerun until a favorable sample draw appears.")
 n(a,"Only the original weighting contrast is primary; all other comparisons are exploratory. The method suite and five supplementary controls were also predeclared before external scoring. Descriptive rankings and seed variation are not multiplicity-controlled significance claims.")

 a=page('External results and the primary hypothesis')
 n(a,'Table 1. External 1 s-gap results. Errors in metres. Point ADE shows mean +/- SD of fitted-seed means. All other entries are seed-averaged; deterministic controls need one evaluation. G=generative mean-of-six point rule.')
 rows=[]
 for name in MODELS:
  value=get(s,name,1,'ade_point');spread=sd(s,name,1,'ade_point')
  rows.append([LABELS[name]+(' (G)' if name in('conditional_vae','trajectory_diffusion') else ''),'1' if name in('cv','ca') else '6',number(get(s,name,1,'gap_end_error')),number(value)+(f' +/- {number(spread)}' if spread is not None else ''),number(get(s,name,1,'fde_point')),number(get(s,name,1,'minade6')),number(get(s,name,1,'minfde6')),number(get(s,name,1,'energy_score'))])
 t(a,['Method','K','Gap end','Point ADE +/- SD','Point FDE','minADE','minFDE','Energy'],rows,[.215,.045,.085,.19,.12,.11,.11,.11])
 p(a,primary_text(s))
 c=s.get('primary_paired_contrast')
 if c:
  if c['ci95'][0]>0:p(a,'The learned GRU does not support the expected weighting benefit on the frozen external cohort. The result favors the distance rule for this prespecified endpoint, while leaving the broader family comparisons exploratory.')
  elif c['ci95'][1]<0:p(a,'The paired estimate supports lower endpoint error for learned weighting under this frozen cohort and resource protocol. It does not establish full-WOMD improvement or isolate causal interaction between real vehicles.')
  else:p(a,'The paired estimate does not resolve a clear improvement for either weighting rule. The uncertainty and modest effect should remain visible rather than treating a nominal ranking as a confirmed benefit.')
 n(a,'K=1 and K=6 oracle coverage are different candidate-set sizes. Generative point means can lie between coherent sampled paths. Complete per-seed, per-gap and selected-sample metrics are retained in the result CSVs.')
 h(a,'Unranked generative sample diagnostics')
 t(a,['Head','Point ADE','First-sample ADE','Mean sample ADE','Sample spread'],[[LABELS[name],number(get(s,name,1,'ade_point')),number(get(s,name,1,'ade_selected')),number(get(s,name,1,'mean_sample_ade')),number(get(s,name,1,'sample_spread'))]for name in['conditional_vae','trajectory_diffusion']],[.28,.16,.20,.20,.16])
 n(a,'The selected generative sample is the fixed first draw, without probability ranking. Spread is RMS coordinate displacement around the six-path mean. Diversity can increase while accuracy or energy score worsens.')

 a=page('Gap length, motion, and population sensitivity')
 a.append(('image',ROOT/'output/figures/final_report_comparison.png',7.15,3.2));n(a,'Figure 1. External errors averaged across fitted seeds. Curves compare the same selected-target cohort within each gap. Cross-gap history windows differ by design.')
 moving=[]
 for name in ['cv','distance_gru','learned_gru','scene_attention','tcn_scene','conditional_vae','trajectory_diffusion']:
  moving.append([LABELS[name],number(get(s,name,1,'ade_point',section='by_moving',moving_at_index20=False)),number(get(s,name,1,'ade_point',section='by_moving',moving_at_index20=True)),number(get(s,name,1,'ade_point',section='vehicle_weighted_by_gap'))])
 t(a,['Method','Slow/stationary ADE','Moving ADE','Vehicle-weighted ADE'],moving,[.31,.23,.22,.24])
 slow_count=get(s,'cv',1,'examples',section='by_moving',moving_at_index20=False);moving_count=get(s,'cv',1,'examples',section='by_moving',moving_at_index20=True)
 if slow_count is not None:
  n(a,f"Stratum sizes: {comma(slow_count)} slow/stationary target instances in {comma(get(s,'cv',1,'source_groups',section='by_moving',moving_at_index20=False))} source groups; {comma(moving_count)} moving target instances in {comma(get(s,'cv',1,'source_groups',section='by_moving',moving_at_index20=True))} source groups. A source may contribute to both strata. Fitted-seed repeats do not increase these sample sizes.")
 p(a,"The moving threshold uses speed >=1 m/s at observed index 20, common to every gap. Future braking/turning labels are evaluation strata only. Sparse strata can have few independent groups even when repeated seed rows are numerous; their effects are descriptive. The full exports retain group and target counts.")
 p(a,"Inverse-inclusion weighting reweights target subsampling within retained records. A change in ranking exposes sensitivity to scene balancing, but it does not correct source-shard selection, the complete-label cohort, undetected event overlap, or unobserved real sensor failures.")
 h(a,'Exploratory density and maneuver diagnostics')
 strata=[]
 for section,field,category,label in [('by_density','density','sparse','Sparse'),('by_density','density','crowded','Crowded'),('by_motion','motion','braking','Braking'),('by_motion','motion','turning','Turning'),('by_motion','motion','other_moving','Other moving')]:
  match={field:category}
  if get(s,'cv',1,'examples',section=section,**match)is not None:
   strata.append([label,comma(get(s,'cv',1,'examples',section=section,**match)),comma(get(s,'cv',1,'source_groups',section=section,**match))]+[number(get(s,name,1,'gap_end_error',section=section,**match))for name in['cv','distance_gru','learned_gru','scene_attention']])
 if strata:t(a,['Stratum','N','Groups','CV end','Distance end','Learned end','Scene end'],strata,[.21,.08,.09,.14,.16,.16,.16])
 n(a,'N counts target instances; groups count source clusters. Entries are 1 s-gap endpoint errors in metres. Density counts retained valid candidates at index 40: fewer than four is sparse, otherwise crowded, within the eight-neighbor cap. Maneuver labels prioritize slow speed at index 20, then a final-speed decrease over 2 m/s, then future-path bearing over 15 degrees in the observed target frame. They are post-hoc label heuristics, not verified maneuver annotations or causal interaction labels. Sparse and turning strata are small; no subgroup significance claim is made.')

 a=page('Context ablations and diagnostic sensitivity')
 ablations=ctx.get('ablations',{})
 if ablations:
  entries=ablations.get('comparisons',ablations.get('rows',[]));head=ablations.get('headers',['Variant','Gap end (1 s)','Point ADE (1 s)','minADE@6'])
  if entries and isinstance(entries[0],dict):
   entries=[[r.get('name',r.get('variant','')),number(r.get('gapend1')),number(r.get('pointADE1')),number(r.get('minADE6_1'))]for r in entries]
  if entries:t(a,head,entries,[.34,.22,.22,.22])
  chosen=ablations.get('selection',{})
  if chosen:
   p(a,f"The validation-selected neural architecture is {LABELS.get(chosen.get('model'),chosen.get('model','the selected neural model'))}. Selection compares the twelve trainable variants using {chosen.get('rule','mean main-run validation point-ADE plus endpoint error across three seeds before external scoring')}; CV and CA are comparison baselines rather than fitted selection candidates. The five secondary settings retain the target cohort and source split: no neighbors, no maps, 16 neighbors/32 map points, 8/64, and 16/64. Retrained settings use three seeds and the same epoch budget.")
   p(a,'Architecture selection and all five control settings were frozen before main external scoring. Supplementary fitting continued under that frozen protocol while main external evaluation and analysis proceeded. The control code, input policies and training settings were not changed in response to those errors; secondary scoring followed completion of all fifteen retrained fits.')
   if chosen.get('model')=='target_gru':p(a,'The frozen validation rule selected the target-only GRU, which ignores both maps and neighbors. These context removal/cap settings are therefore expected zero-effect controls rather than evidence that changing social fusion has no value in every model.')
   elif chosen.get('model')=='target_map_gru':p(a,'The selected target-plus-map GRU ignores neighbors. Neighbor removal and neighbor-cap changes are expected zero-effect controls for this architecture; map removal/cap changes remain active comparisons.')
  controls=ablations.get('exploratory_five_control_family',[])
  if controls:
   h(a,'Exploratory retrained-control minus main point-ADE contrasts')
   control_rows=[]
   for row in controls:
    interval=row.get('ci95');adjusted=row.get('holm_adjusted_approximate_p')
    control_rows.append([row['case'],signed(row.get('difference_m')),
      f"[{signed(interval[0])}, {signed(interval[1])}]"if interval else'-',f'{adjusted:.4g}'if adjusted is not None else'-'])
   t(a,['Retrained setting','ADE difference (m)','Nominal 95% interval (m)','Holm-adjusted approximate p'],control_rows,[.25,.18,.33,.24])
   n(a,'Negative differences favor the retrained control over the primary 8-neighbor/32-map-point architecture. These five contrasts form their own exploratory Holm family, separate from the twelve neural-versus-CV contrasts. Each uses 20,000 paired source-group draws after fitted-seed averaging; intervals remain nominal and unadjusted. The same centered-bootstrap approximation and dependence limits apply. Gap-end and minADE entries above are descriptive.')
   if all(row.get('ci95')and row['ci95'][0]<=0<=row['ci95'][1]for row in controls):p(a,'All five control intervals include zero. The exploratory analysis does not resolve a point-ADE advantage from either dropping context or increasing the context caps. Nominal rankings remain useful descriptive measurements, rather than a reason to replace the frozen primary input policy.')
 else:
  p(a,'Context-removal and cap experiments are analyzed only when their completed supplementary exports exist. They are separate from the main fourteen-family fitting run and do not replace the primary learned-versus-distance contrast.')
 h(a,'What the ablation can identify')
 t(a,['Comparison','Interpretation boundary'],[
 ['Target GRU vs target + map GRU','A trained static-map control, retaining the same target-history family.'],
 ['Target + map vs social GRU variants','Tests predictive value of available neighbors under this cohort and optimization budget; no causal neighbor inference.'],
 ['Inference-only removal (conceptual contrast)','Removing an input from an already trained model shifts its input distribution. This differs from the reported retrained controls; no additional inference-only result is claimed here.'],
 ['Retrained removal variants','A separate fitting comparison with its own complete seed/checkpoint records; shared budgets still do not ensure equal optimization.'],
 ['Higher neighbor or map caps','Tests context truncation while holding cohort/source selection fixed. More context can improve or confuse a compact model, and can increase compute.'],
 ],[.31,.69])
 p(a,f"The main cap truncates {comma(mf.get('neighbor_cap_truncated_examples'))} fit/tune target/mask pairs and {comma(me.get('neighbor_cap_truncated_examples'))} external pairs. These counts are input-policy diagnostics, not evidence that the removed agents would improve prediction. Complete cap variants preserve target IDs, masks, splits, and labels.")
 n(a,'All reported final removal rows are separately retrained variants. Context and removal contrasts are exploratory. An improvement in one gap, subgroup, or input setting does not establish a universally better family.')

 a=page('Computation and qualitative error analysis')
 runtime=ctx.get('runtime',[]);runtime=runtime.get('rows',[]) if isinstance(runtime,dict) else runtime
 if runtime:
  rr=[]
  for r in runtime:
   rr.append([LABELS.get(r['model'],r['model']),comma(r.get('parameters_allocated')),comma(r.get('parameters_connected_to_training_loss')),number(r.get('milliseconds_per_batch'),1)])
  t(a,['Method','Allocated parameters','Loss-connected parameters','Median ms / batch'],rr,[.31,.23,.26,.20])
  timing=runtime[0]
  n(a,f"Timing protocol: main 8-neighbor/32-map-point inputs, seed-0 checkpoints, {timing.get('device','CPU')}, {timing.get('threads','recorded')} threads, batch size {timing.get('batch_size','recorded')}, {timing.get('warmups','recorded')} warmups and {timing.get('repeats','recorded')} repeats. Values show median local batch time rather than deployed online latency; fitting jobs are inactive during this audit.")
 else:p(a,'Runtime and parameter exports will populate this page after the completed suite is analyzed.')
 p(a,"Loss-connected counts indicate parameters with a gradient tensor for the training objective, not importance. The learned GRU scorer and distinct advanced encoders have different active capacities. Generative encoder forecast heads remain allocated and computed but are disconnected from their losses. Timing must include the CVAE's six prior decodes and diffusion's six 32-level DDIM chains.")
 diagnostic=ctx.get('diagnostic',{});case=ROOT/'output/figures/final_report_cases.png'
 if case.exists():a.append(('image',case,7.15,4.8));n(a,'Figure 2. Two reproducibly selected external cases: the largest CV gap-end error, and the middle lexical scenario/target ID among index-20-moving cases after excluding that first case. The validation-selected architecture and seed 0 are fixed for both illustrations; cases are not chosen for learned-model improvement.')
 weights=ROOT/'output/figures/final_attention_weights.png'
 if weights.exists():
  a.append(('image',weights,7.15,3.2));n(a,'Figure 3. Conditional weights renormalize attention over currently valid neighbor slots; the lower panels retain raw query mass on neighbors relative to target/map tokens. Zero can indicate an unavailable candidate. Slots remain fixed within an example and do not identify the same vehicles across examples. Scene mixing contextualizes every slot, so these coefficients are descriptive rather than causal agent importance.')
 if diagnostic:p(a,"The saved case export retains selection rules, target/source IDs, checkpoint hashes, replayed trajectories and attention values. Neighbor removal changes the permitted input distribution. Successful and failed reconstructions remain visible rather than choosing cases only because a learned model beats a baseline.")

 a=page('Discussion and completed-study conclusions')
 p(a,primary_text(s))
 h(a,'Exploratory family comparison')
 values=[(get(s,name,1,'ade_point'),name) for name in MODELS];values=[(v,nm) for v,nm in values if v is not None]
 if values:
  best=min(values);cv=get(s,'cv',1,'ade_point');p(a,f"At the 1 s gap, the lowest descriptive point-ADE mean is {LABELS[best[1]]} at {number(best[0])} m, compared with {number(cv)} m for CV. This is a metric/cohort-specific ranking among the methods evaluated. It did not choose the neural architecture for supplementary controls, which used validation utility. It does not establish superiority on oracle coverage, reconstruction, energy score, all gaps, or future data.")
 scene=get(s,'scene_attention',1,'ade_point');vae=get(s,'conditional_vae',1,'ade_point');diffusion=get(s,'trajectory_diffusion',1,'ade_point')
 if scene is not None and vae is not None:
  p(a,f"Scene attention and the CVAE sample mean have closely spaced point-ADE means ({number(scene,4)} and {number(vae,4)} m). A descriptive difference this small does not establish a meaningful separation; no confirmatory scene-versus-CVAE test was specified. Their reconstruction errors, oracle coverage and runtime provide additional distinctions.")
 if diffusion is not None and get(s,'cv',1,'ade_point')is not None and diffusion>get(s,'cv',1,'ade_point'):
  p(a,f"Diffusion performs poorly on the saved external point forecast: {number(diffusion)} m ADE versus {number(get(s,'cv',1,'ade_point'))} m for CV. Its oracle minADE@6 is {number(get(s,'trajectory_diffusion',1,'minade6'))} m. Adding a denoising mechanism therefore does not improve this bounded experiment. The fixed small-data/optimization budget and normalized objective are plausible limitations, not evidence that a different diffusion configuration would succeed.")
 comparisons=ctx.get('statistics',{}).get('exploratory_family',[])
 if comparisons:
  h(a,'Exploratory neural-minus-CV contrasts at the 1 s gap')
  comparison_rows=[]
  for row in comparisons:
   interval=row.get('ci95');adjusted=row.get('holm_adjusted_approximate_p')
   comparison_rows.append([LABELS.get(row['model'],row['model']),signed(row.get('difference_m')),
     f"[{signed(interval[0])}, {signed(interval[1])}]"if interval else'-',f'{adjusted:.4g}'if adjusted is not None else'-'])
  t(a,['Method','ADE difference (m)','Nominal 95% interval (m)','Holm-adjusted approximate p'],comparison_rows,[.25,.18,.33,.24])
  n(a,'Negative differences favor the named neural variant over CV. These twelve comparisons use 20,000 paired source-group bootstrap draws after averaging fitted seeds. Nominal intervals are unadjusted; Holm stepdown applies only to the twelve reported two-sided centered-bootstrap approximate p values. The plus-one Monte Carlo correction gives a minimum raw p of 1/20,001, rather than zero. The approximation has no finite-sample randomized-treatment guarantee. Unidentified source dependence remains a limitation.')
 p(a,"The completed comparison can support a bounded applied result even when a proposed learned method fails. Strong short-horizon kinematics, slow-target prevalence, uncertain neighbor relevance, context caps, differing objective scales, and limited optimization can all affect rankings. Generative sample diversity can worsen point prediction or energy score; a mean path can average mutually incompatible behaviors.")
 h(a,'Material limitations')
 t(a,['Limit','Practical implication'],[
 ['Selective population','Convenience shards, at most two vehicles per source, and continuous-label eligibility restrict generalization. Weighting sensitivity addresses only one part of that selection.'],
 ['Dependence uncertainty','Moving-trajectory overlap screening finds some repeated events but cannot rule out all related trips, locations, changed IDs, or missing signatures.'],
 ['Annotation model','Withholding valid offline labels while leaving neighbors available does not validate physical occlusion, online detection, or tracker identity failures.'],
 ['Unequal capacity and optimization','Shared hidden width, output dimensions and epochs do not equalize total/active parameters, objective scale, inference cost, or tuning quality.'],
 ['Exploratory multiplicity','Family, gap, subgroup, weighting and removal rankings exceed the single primary question. Unadjusted descriptive patterns are not confirmatory tests.'],
 ],[.27,.73])
 n(a,'Conclusion: this final project completes an auditable course-scale comparison under an explicit protocol. The evidence does not establish a new algorithm, state-of-the-art forecasting, calibrated uncertainty, causal interaction discovery, or deployment safety.')

 a=page('Professor feedback, contributions, and disclosure')
 t(a,['Visible feedback','Completed response and evidence'],[
 ['Reflective title','Position reconstruction and future forecasting appear explicitly in the title and model/output definitions.'],
 ['Proper references','A dedicated bibliography and source-linked method descriptions cover motion forecasting, social attention, convolutional/graph/latent mechanisms, and generative heads.'],
 ['Why only a GRU?','GRU variants remain matched controls. The completed suite also includes a GRU-free scene model, causal TCN, graph attention, latent bottleneck, CVAE and diffusion heads.'],
 ['Small dataset','Separate fit/tune and external cohorts replace the two-fixture-only evidence. Counts, exclusions, hashes, overlap screening, target selection, and cap bias remain explicit.'],
 ['Meaning of dynamic weights','Masked time-dependent relevance scores and model-specific attention semantics are defined. Conditional slot weights and removal diagnostics do not assert causal influence.'],
 ['Baseline identity','Two physical controls, target/map controls, three GRU weighting rules, a hybrid, and six advanced/generative variants have completed run records and external metrics.'],
 ],[.26,.74])
 h(a,'Student roles and contributions')
 t(a,['Contributor','Assigned responsibilities'],[
 ['Sriman','Data preparation, EDA, masks, baselines, evaluation, dataset/results sections.'],
 ['Vamsi','Encoders, interaction model, reconstruction/decoding, training, related work/methods.'],
 ['Both','Cross-review, interpretation, report, and presentation.'],
 ],[.20,.80])
 n(a,"The screenshots expose six readable professor comments and one collapsed additional comment. Its unseen text cannot be certified as resolved. No final rubric was supplied, no professor acceptance is guaranteed, and no Blackboard submission or email is claimed. The separate midterm artifact is preserved.")

 a=page('Reproducibility and execution appendix')
 t(a,['Artifact / command','Purpose'],[
 ['Source and tests','src/is755_motion/{data,models,attention,advanced,generative}.py and tests/ implement the parser, causal boundaries, actual mechanisms, metric semantics and sampling invariances.'],
 ['Data manifests and overlap audit','womd_final_train.manifest.json, womd_final_external.manifest.json, and womd_final.overlap.json identify source paths, checksums, exclusions, splits, cohorts, context caps and accepted overlap components.'],
 ['Fit/tune phase','scripts/run_final_suite.py launches bounded method/seed jobs. Each run records code/data hashes, optimizer settings, training curves, validation selection, best checkpoint and completion metadata.'],
 ['External evaluation phase','scripts/run_final_experiments.py --phase evaluate loads frozen checkpoints and a wholly test-only external NPZ, then exports per-example errors and source-group primary uncertainty.'],
 ['Report and slides','scripts/build_final_report.py regenerates this PDF, docs/final_report.md, output/presentation/final_slides.json and speaker notes from completed exports.'],
 ['Archive distribution','Raw/processed registered data and credentials remain outside the submission archive. Reproduction requires the user\'s authorized official data access and the recorded release/files.'],
 ],[.30,.70])
 complete=ctx.get('training',{});p(a,f"The main fit-phase completion record contains {comma(len(complete.get('fits',[])))} neural fits and reports {number(complete.get('elapsed_seconds'),1)} seconds elapsed for its bounded parallel orchestration. Every displayed score comes from saved external prediction rows; three seeds are model repetitions rather than independent scenes. A separate audit recomputes displayed metrics and checks complete model/seed/target pairing.")
 supplementary=ctx.get('supplementary',{})
 if supplementary:p(a,f"The supplementary completion record contains {comma(len(supplementary.get('fits',[])))} retrained fits and reports {number(supplementary.get('elapsed_seconds'),1)} seconds for its own orchestration. Main and supplementary timings describe separate bounded phases; they are not single-target inference latency.")
 verification=ctx.get('verification',{});checks=verification.get('tests',{})
 if checks:p(a,f"The saved final code check records {comma(checks.get('passed'))} passed tests and {comma(checks.get('subtests_passed'))} passed subtests, with {comma(checks.get('failed'))} failures. Dependency validation reports: {verification.get('dependencies',{}).get('result','See verification export.')} These checks support implementation correctness; they do not establish population performance.")
 if complete.get('fits'):
  h(a,'Completed main-fitting inventory')
  inventory=[]
  for name in MODELS[2:]:
   runs=sorted([r for r in complete['fits'] if r['model']==name],key=lambda r:r['seed'])
   inventory.append([LABELS[name],str(len(runs)),' / '.join(str(r.get('selected_epoch','-'))for r in runs),number(np.mean([r['elapsed_seconds']for r in runs]),1)if runs else'-'])
  t(a,['Method','Fits','Selected epochs (seeds 0 / 1 / 2)','Mean fit time (s)'],inventory,[.28,.10,.40,.22])
  n(a,'Main methods share an 18-epoch ceiling; validation selects earlier checkpoints. Per-fit elapsed time includes validation and local parallel contention. It is distinct from the measured inference benchmark and the suite orchestration wall time. Supplementary retrained settings have separate completion records.')
 n(a,'The README provides the executable acquisition, preprocessing, testing, fit/freeze, external-evaluation and reporting sequence. Saved configurations and hashes govern reproduction, including supplementary context paths. External scores must not be used to rerun architecture selection.')

 a=page('References')
 for text,url in REFS:a.append(('ref',text+' '+url))
 n(a,'Official schemas: https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/protos/scenario.proto and map.proto. Source records and generated artifacts supply the project-specific counts and measured results; source literature does not establish the comparative outcomes reported here.')
 return pages

def create_slides(ctx):
 s,mf,me=ctx['summary'],ctx['fit_manifest'],ctx['external_manifest'];slides=[]
 def add(kind,title,notes='',**data):slides.append(dict(kind=kind,title=title,notes=notes,**data))
 add('cover','Interaction-aware vehicle position\nreconstruction and trajectory forecasting\nunder missing observations',
     'Controlled comparison of established compact forecasting mechanisms. The target is known and annotations are artificially withheld.',subtitle='IS 755 Final Project\nTeam Vision\nVamsi and Sriman')
 add('columns','Can neighbors improve a temporarily unobserved vehicle estimate?',
     'The primary hypothesis is learned versus distance weighting at the one-second missing-interval endpoint. Advanced families are exploratory comparisons. The task does not certify physical visibility.',columns=[
      dict(title='Known target',body='A tracked vehicle loses its own annotations for 0.5, 1 or 2 seconds.'),
      dict(title='Available context',body='Neighbor annotations and static lane geometry remain available up to each reconstruction step.'),
      dict(title='Two outputs',body='Reconstruct hidden positions. Forecast three seconds after a shared later cutoff.')])
 add('table','Every model receives the same target and gap protocol',
     'Indices are inclusive. Actual timestamps drive integration. Twenty-one observations span about two seconds. Gap comparisons also change the earlier observed window.',table=dict(headers=['Gap','Observed target','Hidden target','Future labels'],rows=[['0 s','20-40','None','41-70'],['0.5 s','15-35','36-40','41-70'],['1 s','10-30','31-40','41-70'],['2 s','0-20','21-40','41-70']],widths=[.15,.30,.26,.29]),footnote='Custom cutoff index 40. This differs from the official WOMD index-10 prediction challenge.')
 add('table','Separate source cohorts support fitting and external evaluation',
     'All target instances and masks from a source stay together. Counts identify source-record/track pairs, rather than proven globally unique physical vehicles. The external sample comes from reserved official validation windows. Three seeds do not multiply independent targets.',table=dict(headers=['Partition','Groups','Target instances','Target/mask pairs'],rows=[['Training',comma(mf.get('groups_by_split',{}).get('train')),comma(mf.get('targets_by_split',{}).get('train')),comma(mf.get('examples_by_split',{}).get('train'))],['Validation',comma(mf.get('groups_by_split',{}).get('val')),comma(mf.get('targets_by_split',{}).get('val')),comma(mf.get('examples_by_split',{}).get('val'))],['External',comma(me.get('contributing_source_groups')),comma(me.get('selected_targets')),comma(me.get('examples'))]],widths=[.25,.23,.26,.26]),footnote='At most two eligible target instances per source, selected by an ID hash. Four masks per target.')
 add('text','Data auditing exposes dependence and selection limits',
     'Multi-track fingerprints identify one overlapping pair within the external cohort and group those windows. Negative screening does not establish independence. The source cap changes population weighting; inverse-inclusion sensitivity addresses only within-source subsampling.',paragraphs=['Two malformed final fit/tune records are excluded without guessed alignment.','One accepted overlapping pair stays inside the external set and shares a source group.','A source-balanced target cap and complete-label cohort limit population generalization.'])
 add('table','Fourteen methods cover distinct mechanism families',
     'These are compact implementations rather than reproductions of named driving systems. Sources: Social Attention, AgentFormer, Scene Informer, Wayformer, TCN, GAT, Perceiver, CVAE, DDPM and DDIM. Full references accompany the report.',table=dict(headers=['Role','Variants'],rows=[['Physical controls','Constant velocity, constant acceleration'],['Target and map controls','Target GRU, target + map GRU'],['Primary weighting ablation','Equal, distance, learned GRU'],['History sensitivity','Transformer/GRU hybrid'],['Advanced encoders','Scene attention, causal TCN, graph attention, latent attention'],['Generative heads','Conditional VAE, residual-trajectory diffusion']],widths=[.34,.66]))
 add('columns','The primary GRU comparison changes the weighting rule',
     'The scorer uses target hidden state, neighbor hidden state and relative position/velocity. Shared parameter shapes do not imply identical loss-connected parameter counts. Source: Social Attention https://arxiv.org/abs/1710.04689',columns=[dict(title='Equal and distance',body='Uniform weights or normalized 1 / (1 + distance).\n\nCandidates, recurrent encoders, decoder and masks remain paired.'),dict(title='Learned',body='Masked scores depend on motion history and the current target estimate.\n\nWeights update as available evidence changes.')],footnote='Primary endpoint: learned-minus-distance position error at the end of a 1 s gap.')
 add('columns','Advanced encoders change how context enters the forecast',
     'TCN: Bai et al. 2018, https://arxiv.org/abs/1803.01271. Graph attention: Velickovic et al. 2018, https://arxiv.org/abs/1710.10903. Latent bottleneck: Jaegle et al. 2021, https://proceedings.mlr.press/v139/jaegle21a.html',columns=[dict(title='Causal TCN',body='Dilations 1, 2, 4, 8\n\n31-state receptive field\n\nTarget-query scene attention',fontSize=24),dict(title='Graph attention',body='Two directed message layers\n\nRelative motion edge features\n\nNeighbor-to-neighbor evidence',fontSize=24),dict(title='Latent attention',body='Eight learned latent queries\n\nCompressed scene transformer\n\nTarget-state readout',fontSize=24)])
 add('columns','Generative heads produce six unranked future samples',
     'The CVAE uses a learned conditional prior and a separate supervised posterior, 16 latent dimensions, a fixed 10 m residual scale, and beta rising to 0.01 over five epochs. Diffusion uses 32 cosine noise levels and deterministic DDIM sampling with eta zero. Its fixed clean-residual guard is 80 m per coordinate. These are compact conditional generation heads, without a calibrated probability claim. Sources: Sohn et al. 2015, https://papers.nips.cc/paper/2015/file/8d55a249e6baa5c06772297520da2051-Paper.pdf; Ho et al. 2020, https://arxiv.org/abs/2006.11239; Song et al. 2021, https://arxiv.org/abs/2010.02502; Nichol and Dhariwal 2021, https://proceedings.mlr.press/v139/nichol21a.html',columns=[dict(title='Conditional VAE',body='Learned prior conditioned on permitted context\n\nPosterior sees labels only in supervised training\n\n16 latent dimensions'),dict(title='Trajectory diffusion',body='Noise prediction on normalized residual paths\n\n32 cosine levels with deterministic DDIM\n\nFixed +/-80 m residual guard')],footnote='The point forecast is the sample mean. A fixed first sample is reported separately from point and oracle metrics.')
 add('table','A frozen fit phase precedes external scoring',
     'Each neural variant receives three fitted seeds and an 18-epoch budget. Checkpoint selection uses validation point ADE plus nonzero-gap endpoint error. The external partition does not select architecture, epochs, or a favorable sample bank. Family comparisons beyond the primary weighting contrast are exploratory. Fixed per-example generative seeds preserve sampling under batching and reordering.',table=dict(headers=['Control','Rule'],rows=[['Fitting','12 neural variants, 3 seeds, width 48, 18 epochs, Adam 0.001'],['Checkpoint selection','Validation point ADE + mean nonzero-gap endpoint error'],['Point forecast','Highest-logit path, or mean of six unranked generative samples'],['Coverage','minADE/minFDE with K=6 learned forecasts, K=1 physical controls'],['Uncertainty','Paired source-group bootstrap for the single primary contrast']],widths=[.30,.70]))
 c=s.get('primary_paired_contrast')or{};lo,hi=c.get('ci95',[None,None]);finding='Distance weighting is better on this endpoint' if lo is not None and lo>0 else'Learned weighting is better on this endpoint' if hi is not None and hi<0 else'The primary interval does not resolve a clear direction'
 add('finding',finding,'This is the primary contrast; the other predeclared comparisons are exploratory. The interval is conditional on retained source groups and the fitted seed set. It does not establish universal WOMD behavior.',value=signed(c.get('difference'))+' m',body='Learned minus distance GRU\n1 s gap endpoint position error\n\n95% interval ['+signed(lo)+', '+signed(hi)+'] m',footnote='Source-group bootstrap after averaging matched fitted seeds within each target.')
 def result_table(names):return dict(headers=['Method','Point ADE','Point FDE','minADE','Gap end'],rows=[[LABELS[n],number(get(s,n,1,'ade_point')),number(get(s,n,1,'fde_point')),number(get(s,n,1,'minade6')),number(get(s,n,1,'gap_end_error'))]for n in names],widths=[.34,.17,.17,.16,.16],fontSize=19)
 add('table','External 1 s gap results for physical and recurrent controls','All values are in metres and average fitted seeds. Physical controls have one path, while learned methods have six. Ranked point forecasts use the highest-logit path. This family summary does not replace the prespecified paired uncertainty analysis. Discuss exact differences without interpreting every nominal ranking as a significant effect.',table=result_table(MODELS[:9]),tableHeight=430,footnote='Lower is better. Scores describe this selected external cohort.')
 add('table','Advanced and generative families have different tradeoffs','The generative point forecast averages six unranked samples. Oracle minADE can improve through candidate coverage even when point prediction worsens. The report retains per-seed variation, energy score, sample dispersion and fixed first-sample errors. A method can therefore perform well on one metric and poorly on another.',table=result_table(['cv','scene_attention']+MODELS[9:]),tableHeight=405,footnote='All family comparisons are exploratory. No single metric establishes universal superiority.')
 chosen=['cv','distance_gru','scene_attention','tcn_scene','conditional_vae','trajectory_diffusion']
 add('chart','Forecast error changes as the target history becomes stale','The native chart uses point ADE from saved external scores. Larger gaps shift the 21-sample observed target history earlier. The learned-method lines average three fitted seeds, while CV uses one deterministic path. The same target cohort appears within every gap, but history content changes between gaps.',chart=dict(type='line',categories=['0','0.5','1','2'],series=[dict(name=LABELS[n],values=[get(s,n,g,'ade_point')for g in[0,.5,1,2]],fill=color,line=dict(fill=color,width=2))for n,color in zip(chosen,['#748795','#9462a6','#195f7b','#3d9b82','#bb5370','#6c7f41'])],yTitle='Point ADE (m)',xTitle='Target observation gap (s)'),footnote='External selected-target cohort. Gap settings are equally spaced categories; slopes are descriptive.')
 add('table','Motion and sampling sensitivity change the measured population','Moving means speed at least 1 m/s at observed index 20. This stratum is stable across gap settings. Inverse-inclusion weights address the two-vehicle source cap within sampled records. They do not correct convenience-shard sampling, the complete-label rule, or undetected event dependence.',table=dict(headers=['Method','Slow/stationary ADE','Moving ADE','Vehicle-weighted ADE'],rows=[[LABELS[n],number(get(s,n,1,'ade_point',section='by_moving',moving_at_index20=False)),number(get(s,n,1,'ade_point',section='by_moving',moving_at_index20=True)),number(get(s,n,1,'ade_point',section='vehicle_weighted_by_gap'))]for n in ['cv','distance_gru','scene_attention','tcn_scene','conditional_vae','trajectory_diffusion']],widths=[.30,.24,.22,.24],fontSize=19),footnote='1 s gap. Actual target and group counts accompany the complete result exports.')
 rt=ctx.get('runtime',[]);rt=rt.get('rows',[])if isinstance(rt,dict)else rt
 cost=[]
 for name in ['distance_gru','scene_attention','tcn_scene','graph_attention','latent_attention','conditional_vae','trajectory_diffusion']:
  r=next((r for r in rt if r['model']==name),{});cost.append([LABELS[name],comma(r.get('parameters_allocated')),comma(r.get('parameters_connected_to_training_loss')),number(r.get('milliseconds_per_batch'),1)])
 ablation_rows=ctx.get('ablations',{}).get('rows',ctx.get('ablations',{}).get('comparisons',[]))
 native_ablation=[]
 for row in ablation_rows:
  if isinstance(row,dict):native_ablation.append([row.get('name',row.get('variant','')),number(row.get('pointADE1')),number(row.get('gapend1'))])
 if native_ablation:
  compact_cost=[]
  for name in ['distance_gru','scene_attention','tcn_scene','conditional_vae','trajectory_diffusion']:
   row=next((r for r in rt if r['model']==name),{});compact_cost.append([LABELS[name],comma(row.get('parameters_connected_to_training_loss')),number(row.get('milliseconds_per_batch'),1)])
  cost_timing=rt[0]if rt else{}
  cost_footnote=f"1 s external errors (m). CPU batch {cost_timing.get('batch_size','recorded')}, {cost_timing.get('threads','recorded')} threads, {cost_timing.get('warmups','recorded')} warmups/{cost_timing.get('repeats','recorded')} repeats; amortized throughput."
  add('two_tables','Context sensitivity and computation accompany accuracy','The neural architecture for the five retrained context settings is selected among the twelve trainable variants using mean validation utility before external scores. CV and CA remain comparison baselines, rather than fitted selection candidates. These exploratory ablations retain source/target cohorts. Runtime includes actual sampling. Shared width and epochs do not equalize capacity or compute. Loss-connected counts indicate gradient-tensor presence, not parameter importance.',tables=[dict(title='Retrained context settings',headers=['Setting','Point ADE','Gap end'],rows=native_ablation,widths=[.48,.26,.26],fontSize=18),dict(title='Measured local cost',headers=['Method','Connected params','ms / batch'],rows=compact_cost,widths=[.43,.33,.24],fontSize=18)],footnote=cost_footnote)
 else:
  add('table','Measured cost complements accuracy comparisons','Allocated and loss-connected parameters differ because unused forecast heads remain in the generative encoder. Timing includes actual sampling. Shared width and epoch budgets do not exactly match model capacity or compute. The loss-connected count records gradient-tensor presence, rather than parameter importance.',table=dict(headers=['Method','Allocated','Loss-connected','ms / batch'],rows=cost,widths=[.33,.24,.25,.18],fontSize=19),footnote='Local CPU throughput with recorded batch size and thread count. This is not deployed online latency.')
 case=ROOT/'output/figures/final_slide_cases.png'
 if case.exists():add('image','Replayed cases expose remaining failure modes','The first case has the largest CV gap-end error. The second is the middle lexical scenario/target ID among index-20-moving targets, excluding the first. Shading marks the one-second reconstruction gap; later errors compare point forecasts. Vertical scales differ. The validation-selected architecture and seed 0 were fixed for illustration. Cases are not selected merely to demonstrate a learned-model gain. Removing neighbors changes the input distribution. Contextualized attention weights do not identify causal importance of individual vehicles.',path=str(case),alt='External position errors during reconstruction and forecasting',body='Shading marks the 1 s gap. Later errors compare point forecasts. The two panels use separate vertical scales.')
 else:add('text','Context sensitivity and failure analysis limit broad claims',paragraphs=['Context caps remove many available agents from dense scenes.','Neighbor removal changes the input distribution.','Attention and sample diversity do not establish causal relevance or calibrated uncertainty.'],notes='The final report records actual supplementary comparisons where completed; no unrun ablation is presented as evidence.')
 final_primary=f"Learned minus distance endpoint error: {signed(c.get('difference'))} m; 95% interval [{signed(lo)}, {signed(hi)}] m."
 add('text','The completed study answers a bounded empirical question','The completed comparison makes no algorithmic-novelty, named-model-reproduction, physical-occlusion safety, uncertainty-calibration or faculty-acceptance claim. Full primary references accompany the final report.',paragraphs=[final_primary,'Fourteen compact variants are compared under one audited task and frozen external evaluation.','The report preserves negative results, selection limits, and actual computation.'],fontSize=25,footnote='Team Vision. Full references, source manifests, checkpoints and reproducibility instructions accompany the report.')
 extra_notes={
  0:'Primary data source: Ettinger et al., WOMD (ICCV 2021), https://arxiv.org/abs/2104.10133. The report and saved manifests identify the exact registered release, files, target-selection policy and custom task.',
  4:'The cache counts serialized records rather than independent traffic events. The hash-based two-target cap changes population weighting without using future motion. A negative trajectory-overlap screen cannot establish source independence.',
  5:'Forecasting context: AgentFormer https://arxiv.org/abs/2103.14023; Scene Informer https://arxiv.org/abs/2309.13893; Wayformer https://arxiv.org/abs/2207.05844. Missing-observation context: Liao et al. https://doi.org/10.24963/ijcai.2024/756; Krueger et al. https://doi.org/10.1109/LRA.2022.3196459. These sources establish prior mechanisms; they do not establish our comparative results. The compact implementations are not named-paper reproductions.',
  6:'Candidate IDs are fixed using the last observed target state. Invalid candidates receive zero weight; an empty valid set gives zero neighbor context. Conditional scene-token weights are contextualized by previous token mixing and cannot be interpreted as causal physical-agent influence.',
  7:'The TCN uses depthwise separable causal kernel-3 convolutions with per-time channel normalization. Its 31-state field covers the complete 21-sample target history, but not every early state of a 41-slot neighbor stream. The graph and latent models change context fusion rather than the masking protocol.',
  8:'Each generative fit independently trains the same scene-reconstructor architecture; it does not reuse frozen scene-attention weights. The CVAE objective averages normalized forecast-coordinate MSE (10 m residual scale), adds gap MSE in square metres, and averages KL across 16 latent dimensions with the stated beta anneal. It is a weighted surrogate, not a calibrated likelihood. The diffusion objective uses noise MSE plus gap MSE. Six samples are unranked; uniform empirical masses are not learned mode probabilities. Original scored forecast heads remain allocated and computed but have no gradient path to either generative objective.',
  9:'Architecture selection compares twelve fitted neural variants by mean three-seed validation utility before external scoring; CV and CA are external references rather than fitted selection candidates. The method suite and five supplementary controls were also predeclared. The original weighting contrast is primary; the other comparisons are exploratory. Matching width, heads and epochs does not match active capacity, objective scale, optimization quality or runtime.',
  10:f"The primary estimate uses {comma(me.get('selected_targets'))} source-record/track target instances in {comma(c.get('source_group_clusters'))} detected source groups. Average matched errors over the three fitted seeds before the 2,000-draw source-group bootstrap. Interpret the interval and declared sign together rather than treating the point ranking as a confirmed benefit. This is separate from the earlier development-pilot result.",
  11:'Three fitted seeds are repeated model fits, not three times as many traffic scenes. Oracle minima choose complete candidate paths and may choose different modes for ADE and FDE. Physical baselines use K=1 and learned methods K=6. Point forecasts and oracle coverage answer different questions; seed SD and full per-example rows are retained in the report/exports.',
  12:'Scene attention and CVAE have nearly identical one-second point-ADE means; their small descriptive difference does not establish a meaningful separation. Diffusion has worse point and oracle error than CV under this fixed budget. The energy score and sample dispersion accompany accuracy without establishing probability calibration.',
  13:'The native chart treats the four gap settings as categories, so equal horizontal spacing does not imply equal elapsed-time differences or justify slope comparisons. The report figure uses numeric gap spacing. Each larger gap also shifts the entire observed target window earlier, changing history content as well as staleness.',
  14:'At the one-second gap, slow/stationary strata contain 330 target instances and 204 source groups; moving strata contain 231 instances and 154 groups. Source groups may occur in both strata. Inverse-inclusion weights correct only target subsampling inside retained source records, not convenience-shard selection, invalid-label exclusions or hidden source dependence.',
  17:'Six readable professor comments are addressed with evidence. One collapsed additional comment and the unreleased final rubric cannot be certified as resolved. No course submission or faculty acceptance is claimed.',
 }
 timing=rt[0]if rt else{}
 chosen_model=ctx.get('ablations',{}).get('selection',{}).get('model')
 extra_notes[15]=f"The validation-selected neural architecture is {LABELS.get(chosen_model,chosen_model or 'recorded in selection_frozen.json')}. The five retrained controls have three seeds each and retain targets, masks and source groups. Their uncertainty analysis is an exploratory five-test Holm family, separate from the twelve neural-minus-CV point-ADE comparisons. Local timing is median batch time for batch size {timing.get('batch_size','recorded')}, {timing.get('threads','recorded')} CPU threads, {timing.get('warmups','recorded')} warmups and {timing.get('repeats','recorded')} repeats, with fitting jobs inactive. Loss-connected counts mean autograd gradient-tensor presence for the actual objective on the audit batch, including zero-valued gradients; they are not parameter-importance scores or a proof of reachability for every example."
 for index,note in extra_notes.items():slides[index]['notes']+='\n\n'+note
 assert len(slides)==18
 return slides

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--results',type=Path,default=ROOT/'artifacts/final')
 ap.add_argument('--prefix',type=Path,default=ROOT/'data/processed/womd_final');ap.add_argument('--preview',action='store_true');ap.add_argument('--slides-only',action='store_true')
 args=ap.parse_args();summary=load(args.results/'external/summary.json');training=load(args.results/'training_complete.json')
 mf=load(str(args.prefix)+'_train.manifest.json');me=load(str(args.prefix)+'_external.manifest.json')
 complete=finished(summary)and len(training.get('fits',[]))==36
 if not complete and not args.preview:raise SystemExit('Final artifacts require all 36 fits and the separate completed 14-model external evaluation.')
 configs=list((args.results/'runs').glob('*/config.json'));config=load(configs[0])if configs else{}
 cache=load(ROOT/'artifacts/final_cache_verification.json')or load(ROOT/'artifacts/womd_cache_verification.json')
 ablations=load(args.results/'analysis/ablation_comparison.json')or load(args.results/'context_comparisons.json')
 ctx=dict(summary=summary,training=training,fit_manifest=mf,external_manifest=me,overlap=load(ROOT/'data/processed/womd_final.overlap.json'),
          cache=cache,config=config,complete=complete,runtime=normalized_runtime(load(args.results/'external/runtime.json')),diagnostic=load(args.results/'external/example_diagnostic.json'),ablations=ablations,pilot=load(ROOT/'artifacts/womd_pilot/summary.json'),statistics=load(args.results/'analysis/statistical_comparisons.json'))
 ctx['verification']=load(args.results/'verification.json')
 ctx['supplementary']=load(args.results/'ablations/training_complete.json')
 ctx['complete']=complete and len(load(args.results/'ablations/training_complete.json').get('fits',[]))==15 and bool(ctx['runtime']) and bool(ctx['diagnostic']) and len(ablations.get('rows',[]))==6 and len(ctx['statistics'].get('exploratory_family',[]))==12
 if not args.preview:
  missing=[]
  if len(load(args.results/'ablations/training_complete.json').get('fits',[]))!=15:missing.append('all 15 supplementary retrained fits')
  runtime_rows=ctx['runtime'].get('rows',[])if isinstance(ctx['runtime'],dict)else ctx['runtime']
  if not runtime_rows or {r.get('model')for r in runtime_rows}!=set(MODELS):missing.append('14-method runtime/parameter export')
  if not ctx['diagnostic']:missing.append('saved qualitative diagnostic')
  if len(ablations.get('rows',[]))!=6 or len(ablations.get('exploratory_five_control_family',[]))!=5:missing.append('completed five-control context-ablation comparison')
  if len(ctx['statistics'].get('exploratory_family',[]))!=12:missing.append('12-method exploratory uncertainty analysis')
  if not (ROOT/'output/figures/final_example.png').exists():missing.append('rendered saved qualitative diagnostic')
  if missing:raise SystemExit('Final report requires '+', '.join(missing))
 plot_results(summary,ROOT/'output/figures/final_report_comparison.png')
 plot_weights(ctx['diagnostic'],ROOT/'output/figures/final_attention_weights.png')
 plot_report_cases(ctx['diagnostic'],ROOT/'output/figures/final_report_cases.png')
 plot_slide_cases(ctx['diagnostic'],ROOT/'output/figures/final_slide_cases.png')
 destination=ROOT/'tmp/pdfs/final_preview.pdf'if args.preview else ROOT/'output/pdf/IS755_Final_Project_Report.pdf'
 markdown=ROOT/'tmp/pdfs/final_preview.md'if args.preview else ROOT/'docs/final_report.md'
 if not args.slides_only:
  render(create_pages(ctx),destination,markdown,document_title=TITLE,header_label='IS 755 | TEAM VISION | FINAL RESEARCH PROJECT',header_date='NOVEMBER 2026',
         footer_label='Audited WOMD subset | Known-target missing annotations | Team Vision',metadata_subject='IS755 final research report',markdown_subtitle='Team Vision: Vamsi and Sriman. Final comparative study with separate external evaluation.',
         page_breaks=[1,9,16],body_font_size=10.4,body_leading=14.0)
  from pypdf import PdfReader
  count=len(PdfReader(destination).pages)
  if not 10<=count<=18:raise RuntimeError(f'Review final report pagination: {count} pages')
 slides=create_slides(ctx);out=ROOT/'output/presentation';out.mkdir(parents=True,exist_ok=True)
 data_path=out/('preview_slides.json'if args.preview else'final_slides.json');data_path.write_text(json.dumps(slides,indent=2)+'\n')
 notes=['# Final project presentation speaker notes','']
 for i,slide in enumerate(slides,1):notes.extend([f'## Slide {i}: {slide["title"].replace(chr(10)," ")}',slide.get('notes',''),''])
 (ROOT/'docs/presentation_speaker_notes.md').write_text('\n'.join(notes)+'\n')
 print(json.dumps(dict(pdf=str(destination),markdown=str(markdown),slides=str(data_path),slide_count=len(slides),complete=ctx['complete']),indent=2))

if __name__=='__main__':main()
