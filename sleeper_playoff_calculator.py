"""Sleeper all-league playoff race: H2H and combined H2H + median records."""
import itertools
from collections import defaultdict
import numpy as np
import pandas as pd
import requests

SIMULATIONS = 100_000
RANDOM_SEED = 2026
PLAYOFF_SPOTS_OVERRIDE = None  # normally use league settings
BASE = ''
SESSION = requests.Session()

def get(path=''):
    r = SESSION.get(BASE + path, timeout=30)
    r.raise_for_status()
    data = r.json()
    if data is None:
        raise ValueError(f'No API data: {path}')
    return data

def load():
    league = get()
    settings = league['settings']
    users = {u['user_id']:u for u in get('/users')}
    rosters = sorted(get('/rosters'), key=lambda r:r['roster_id'])
    ids = {r['roster_id']:i for i,r in enumerate(rosters)}
    names = []
    for r in rosters:
        u = users.get(r.get('owner_id'), {})
        names.append((u.get('metadata') or {}).get('team_name') or u.get('display_name') or u.get('username') or f"Roster {r['roster_id']}")
    n = len(names)
    end = int(settings['playoff_week_start'])-1
    k = int(PLAYOFF_SPOTS_OVERRIDE if PLAYOFF_SPOTS_OVERRIDE is not None else settings['playoff_teams'])
    if not (0 < k < n and 2 <= LAST_COMPLETED_WEEK <= end):
        raise ValueError('Check playoff settings and LAST_COMPLETED_WEEK.')
    median = bool(int(settings.get('league_average_match') or 0))
    div_count = int(settings.get('divisions') or 0)
    divisions = np.array([int(r.get('settings',{}).get('division') or 0) for r in rosters]) if div_count else np.zeros(n,dtype=int)
    if div_count and (0 in divisions or len(set(divisions)) != div_count or div_count > k):
        raise ValueError('Unexpected division assignments; verify league settings.')
    hist = np.empty((LAST_COMPLETED_WEEK,n),float)
    w = np.zeros(n,int); l=w.copy(); t=w.copy(); pa=np.zeros(n,float)
    future=[]
    for week in range(1,end+1):
        rows=get(f'/matchups/{week}')
        if len(rows)!=n or {r['roster_id'] for r in rows} != set(ids):
            raise ValueError(f'Week {week}: missing or duplicate teams; cannot safely compute.')
        groups=defaultdict(list)
        for r in rows: groups[r.get('matchup_id')].append(r)
        if None in groups or any(len(g)!=2 for g in groups.values()):
            raise ValueError(f'Week {week}: expected ordinary head-to-head matchups.')
        for g in sorted(groups.values(),key=lambda g:min(r['roster_id'] for r in g)):
            a,b=(ids[r['roster_id']] for r in g)
            if week>LAST_COMPLETED_WEEK:
                future.append((week,a,b)); continue
            scores=[]
            for r in g:
                p=r.get('custom_points')
                if p is None: p=r.get('points')
                if p is None: raise ValueError(f'Week {week}: missing score')
                scores.append(round(float(p),2))
            x,y=scores
            hist[week-1,a]=x; hist[week-1,b]=y
            pa[a]+=y; pa[b]+=x
            if x>y: w[a]+=1;l[b]+=1
            elif y>x: w[b]+=1;l[a]+=1
            else: t[a]+=1;t[b]+=1
    if (hist==0).all(axis=1).any(): raise ValueError('A supposedly complete week has all zero scores.')
    if median:
        md = np.median(hist,axis=1,keepdims=True)
        w += (hist > md).sum(axis=0); l += (hist < md).sum(axis=0); t += (hist == md).sum(axis=0)
    owners=[set([str(r.get('owner_id'))]+[str(x) for x in (r.get('co_owners') or [])]) for r in rosters]
    return dict(league=league,names=names,divisions=divisions,k=k,end=end,hist=hist,w=w,l=l,t=t,pa=pa,future=future,median=median,owners=owners)

def order(w2,pf,pa,divisions):
    # Descending record, then PF, then PA. Deterministic roster index if exact tie.
    order=np.lexsort((-pa,-pf,-w2),axis=1)
    if len(set(divisions))>1:
        div=divisions[order]
        first=np.zeros_like(order,dtype=bool)
        for d in set(divisions):
            mask=div==d
            first[np.arange(len(order)),mask.argmax(axis=1)]=True
        order=np.take_along_axis(order,np.argsort(~first,axis=1,kind='stable'),axis=1)
    return order

def ranks_from_order(o):
    return np.argsort(o,axis=1)+1


def fmt(p):
    if p == 0: return '0% observed'
    if p == 1: return '100% observed'
    if p < .001: return '<0.1%'
    if p > .999: return '>99.9%'
    return f'{p:.1%}'

def analyze(d, user_id, sims=100_000):
    names=d['names']; n=len(names); k=d['k']; div=d['divisions']; hist=d['hist']; median=d['median']
    w,l,t,pa=(d[x] for x in ('w','l','t','pa')); pf=np.round(hist.sum(axis=0),2); base=2*w+t
    future=d['future']; R=d['end']-len(hist); G=len(future)
    if G != n*R//2: raise ValueError('Unexpected remaining schedule size')
    rng=np.random.default_rng(RANDOM_SEED)
    pooled=np.mean(hist.var(axis=0,ddof=1)); means=.75*hist.mean(axis=0)+.25*hist.mean()
    sd=np.maximum(5,np.sqrt(.65*hist.var(axis=0,ddof=1)+.35*pooled))
    scores=np.round(np.maximum(0,rng.normal(means,sd,size=(sims,R,n))),2)
    sw=np.broadcast_to(base,(sims,n)).copy(); own=np.zeros((sims,n),np.int16); ties=np.zeros_like(own)
    spa=np.broadcast_to(pa,(sims,n)).copy(); outcomes=np.empty((sims,G),np.int8)
    for j,(week,a,b) in enumerate(future):
        x,y=scores[:,week-len(hist)-1,a],scores[:,week-len(hist)-1,b]
        wa=x>y; wb=y>x; tie=x==y
        sw[:,a]+=2*wa+tie; sw[:,b]+=2*wb+tie
        own[:,a]+=wa; own[:,b]+=wb; ties[:,a]+=tie; ties[:,b]+=tie
        outcomes[:,j]=wa.astype(np.int8)-wb.astype(np.int8)
        spa[:,a]+=y; spa[:,b]+=x
    # Keep median wins and ties separate from H2H results so the combined
    # remaining record is counted from the very same simulated scores.
    median_wins=np.zeros_like(own); median_ties=np.zeros_like(ties)
    if median and R:
        md=np.median(scores,axis=2,keepdims=True)
        median_wins=(scores>md).sum(axis=1).astype(np.int16)
        median_ties=(scores==md).sum(axis=1).astype(np.int16)
        sw += 2*median_wins+median_ties
    total_wins=own+median_wins
    total_ties=ties+median_ties
    remaining_decisions=R*(2 if median else 1)
    assert np.array_equal(sw-base[None,:],2*total_wins+total_ties)
    spf=np.round(pf+scores.sum(axis=1),2)
    ranks=ranks_from_order(order(sw,spf,np.round(spa,2),div)); q=ranks<=k
    # Exhaustive record-path bounds, only for head-to-head leagues. Chunked to limit memory.
    exact=not median and G<=20
    possible=np.zeros((n,R+1),np.int64); guaranteed=possible.copy(); counts=possible.copy()
    if exact:
        for start in range(0,1<<G,32768):
            codes=np.arange(start,min(start+32768,1<<G),dtype=np.uint32)
            bits=((codes[:,None]>>np.arange(G,dtype=np.uint32))&1).astype(bool)
            ew=np.broadcast_to(base,(len(codes),n)).copy(); eo=np.zeros_like(ew)
            for j,(_,a,b) in enumerate(future):
                win=bits[:,j]; ew[:,a]+=2*win; ew[:,b]+=2*~win; eo[:,a]+=win; eo[:,b]+=~win
            z=np.zeros_like(ew)
            for i in range(n):
                if len(set(div))==1:
                    poss=(ew>ew[:,i,None]).sum(axis=1)<k; guar=(ew>=ew[:,i,None]).sum(axis=1)<=k
                else:
                    z[:,i]=1; poss=ranks_from_order(order(ew,z,np.zeros_like(z),div))[:,i]<=k
                    z[:,i]=-1; guar=ranks_from_order(order(ew,z,np.zeros_like(z),div))[:,i]<=k; z[:,i]=0
                for m in range(R+1):
                    mask=eo[:,i]==m; counts[i,m]+=mask.sum(); possible[i,m]+=(mask&poss).sum(); guaranteed[i,m]+=(mask&guar).sum()
    current=ranks_from_order(order(base[None,:],pf[None,:],pa[None,:],div))[0]
    bye=max(0,2**int(np.ceil(np.log2(k)))-k)
    overview=[]; details=[]; rooting=[]; mine=[]; patterns=[]; median_splits=[]
    for i in np.argsort(current):
        is_me=str(user_id) in d['owners'][i]; p=q[:,i].mean()
        if R==0: status='Qualified (modeled)' if p==1 else 'Out (modeled)'
        elif exact and guaranteed[i].sum()==(1<<G): status='Clinched*'
        elif exact and not possible[i].any(): status='Eliminated*'
        elif exact: status='Alive*'
        else: status='Not exhaustively checked'
        record=f'{w[i]}–{l[i]}'+(f'–{t[i]}' if t[i] else '')
        row={'Seed':int(current[i]),'Team':names[i]+(' ★' if is_me else ''),'Record':record,'PF':f'{pf[i]:,.2f}','Playoff odds':fmt(p),'Status':status,'#1 seed':fmt((ranks[:,i]==1).mean()),'Bye odds':fmt((ranks[:,i]<=bye).mean()) if bye else '—'}
        overview.append(row)
        if is_me: mine.append({'League':d['league']['name'],'Scoring':'H2H + median' if median else 'H2H','Spots':f'{k}/{n}',**row,'_p':p})
        if R==0: continue
        # H2H leagues: R decisions. Median leagues: 2R decisions.
        # The conditional records exclude future ties, but overall odds include ties.
        for m in range(remaining_decisions,-1,-1):
            mask=(total_wins[:,i]==m)&(total_ties[:,i]==0)
            label='Simulation only'
            if exact:
                label='Out regardless*' if not possible[i,m] else 'In regardless*' if guaranteed[i,m]==counts[i,m] else 'Needs help / tiebreak*'
            details.append({'Team':row['Team'],'Remaining wins':m,'Remaining losses':remaining_decisions-m,'Playoff odds':fmt(q[mask,i].mean()) if mask.any() else 'No samples','Samples':int(mask.sum()),'Scenario':label})
        # Optional finer detail for the user's teams in median leagues. A 2–2
        # combined finish, for example, can come from three different splits.
        if median and is_me:
            for h in range(R,-1,-1):
                for m in range(R,-1,-1):
                    mask=(own[:,i]==h)&(median_wins[:,i]==m)&(total_ties[:,i]==0)
                    median_splits.append({'Team':row['Team'],'H2H finish':f'{h}–{R-h}','Median finish':f'{m}–{R-m}','Combined finish':f'{h+m}–{2*R-h-m}','Playoff odds':fmt(q[mask,i].mean()) if mask.any() else 'No samples','Samples':int(mask.sum())})
        if is_me:
            games=[j for j,(_,a,b) in enumerate(future) if i in (a,b)]
            if R<=5:
                for pattern in itertools.product((1,-1),repeat=R):
                    mask=np.ones(sims,bool); desc=[]
                    for j,want in zip(games,pattern):
                        week,a,b=future[j]; sign=1 if a==i else -1
                        mask &= outcomes[:,j]==sign*want
                        desc.append(f'W{week} {"W" if want==1 else "L"} vs {names[b if a==i else a]}')
                    patterns.append({'Team':row['Team'],'Your results':' / '.join(desc),'Playoff odds':fmt(q[mask,i].mean()) if mask.any() else 'No samples','Samples':int(mask.sum())})
            changes=[]
            for j,(week,a,b) in enumerate(future):
                if week!=len(hist)+1 or i in (a,b): continue
                yes=outcomes[:,j]==1; no=outcomes[:,j]==-1
                if min(yes.sum(),no.sum())<30: continue
                delta=q[yes,i].mean()-q[no,i].mean(); win,lose=(a,b) if delta>=0 else (b,a)
                changes.append((abs(delta),names[win],names[lose]))
            for delta,win,lose in sorted(changes,reverse=True)[:5]:
                rooting.append({'Team':row['Team'],'Root for':win,'Against':lose,'Odds swing (pp)':round(100*delta,2)})
    scenario_title='Scenarios by combined remaining wins (H2H + median)' if median else 'Scenarios by remaining H2H wins'
    tables={'Playoff odds':pd.DataFrame(overview),scenario_title:pd.DataFrame(details)}
    if median_splits: tables['Your H2H and median finish breakdown']=pd.DataFrame(median_splits)
    tables.update({'Your individual H2H game scenarios':pd.DataFrame(patterns),'Your next-week rooting guide':pd.DataFrame(rooting),'Remaining schedule':pd.DataFrame([{'Week':week,'Team A':names[a],'Team B':names[b]} for week,a,b in future])})
    return mine,tables,exact


from IPython.display import display, Markdown
from urllib.parse import quote
from pathlib import Path
from datetime import date

# All required inputs are collected here; no code edits are needed.
def prompt_integer(message, minimum, maximum, default=None):
    while True:
        raw = input(message).strip()
        if not raw and default is not None:
            return default
        try:
            value = int(raw)
            if minimum <= value <= maximum:
                return value
        except ValueError:
            pass
        print(f'Please enter a whole number from {minimum} to {maximum}.')

USERNAME = input('Sleeper username: ').strip()
while not USERNAME:
    USERNAME = input('Please enter your Sleeper username: ').strip()
today = date.today()
default_season = today.year - (today.month <= 2)
SEASON = str(prompt_integer(f'NFL season [{default_season}]: ', 2017, today.year + 1, default_season))
LAST_COMPLETED_WEEK = prompt_integer('Last fully completed regular-season week (e.g. 12): ', 2, 18)
# Optional advanced filter: empty means all leagues.
ONLY_LEAGUE_IDS = []

def api(path):
    r=SESSION.get('https://api.sleeper.app/v1'+path,timeout=30); r.raise_for_status()
    data=r.json()
    if data is None: raise ValueError('No API data: '+path)
    return data

if not USERNAME: raise ValueError('Enter your Sleeper username')
user=api('/user/'+quote(USERNAME,safe='')); uid=str(user['user_id'])
leagues=api(f'/user/{uid}/leagues/nfl/{SEASON}')
if ONLY_LEAGUE_IDS: leagues=[x for x in leagues if str(x['league_id']) in ONLY_LEAGUE_IDS]
print(f'Found {len(leagues)} leagues for {user.get("display_name") or USERNAME}.')
print(f'NFL season {SEASON} | Using completed Week {LAST_COMPLETED_WEEK}; next week to simulate: {LAST_COMPLETED_WEEK+1}')
summary=[]; reports=[]; errors=[]
for league in leagues:
    name=league.get('name','Unknown league'); lid=str(league['league_id']); settings=league.get('settings') or {}
    try:
        end=int(settings.get('playoff_week_start') or 0)-1
        if not int(settings.get('playoff_teams') or 0): raise ValueError('No configured playoffs')
        if league.get('status') in ('pre_draft','drafting'): raise ValueError('Draft not finished')
        if LAST_COMPLETED_WEEK>end: raise ValueError('Regular season already ended before selected baseline; playoff bracket not modeled')
        BASE='https://api.sleeper.app/v1/league/'+lid
        d=load()
        assert len(d['hist']) == LAST_COMPLETED_WEEK, 'Historical week mismatch'
        assert all(week > LAST_COMPLETED_WEEK for week, _, _ in d['future']), 'Schedule includes completed week'
        my,tables,exact=analyze(d,uid,SIMULATIONS)
        summary.extend(my)
        note=f'{name} | Through W{LAST_COMPLETED_WEEK} | {d["k"]} playoff spots | '+('H2H + median' if d['median'] else 'H2H only')
        note+=' | '+(f'{1<<len(d["future"]):,} exact binary paths*' if exact else 'Simulation only (no mathematical clinch/elimination check)')
        reports.append((note,tables)); print('Done:',note)
        if not my: errors.append(f'{name}: no owned/co-owned roster found')
    except Exception as e:
        errors.append(f'{name}: {type(e).__name__}: {e}'); print('Skipped:',errors[-1])

caveat='Historical score simulation, not live projections. The selected completed week applies to every league. Standard record/PF/PA and division seeding; custom commissioner rules are not modeled. *Exact H2H labels assume no future matchup ties and best/worst record-tiebreak ordering. Median leagues and schedules over 20 games use simulation only. 0%/100% observed are not mathematical guarantees. Future PF is simulated; no current-week partial scores used. Remaining record scenarios use H2H wins/losses for H2H leagues and combined H2H + median wins/losses for median leagues. Conditional finish tables exclude future ties; overall odds include ties. Individual game scenarios and rooting guides condition on H2H results only, with median scoring still simulated. No samples means that finish did not occur in the simulations.'
print('\n'+caveat)
summary_df=pd.DataFrame(summary)
Path('my_playoff_odds.csv').unlink(missing_ok=True)
if not summary_df.empty:
    summary_df=summary_df.sort_values('_p',ascending=False).drop(columns='_p').reset_index(drop=True)
    display(Markdown('## Your playoff chances across all leagues')); display(summary_df)
    summary_df.to_csv('my_playoff_odds.csv',index=False)
with open('all_leagues_playoff_report.txt','w',encoding='utf-8') as f:
    f.write(caveat+'\n\nYOUR TEAMS\n'+summary_df.to_csv(sep='\t',index=False)+'\n\n')
    for note,tables in reports:
        display(Markdown('## '+note)); f.write(note+'\n')
        for title,df in tables.items():
            if df.empty: continue
            display(Markdown('### '+title)); display(df)
            f.write(title+'\n'+df.to_csv(sep='\t',index=False)+'\n\n')
    if errors:
        f.write('SKIPPED / WARNINGS\n'+'\n'.join(errors)); print('\nWarnings:\n'+'\n'.join(errors))
print('Saved all_leagues_playoff_report.txt and, if your teams were found, my_playoff_odds.csv (Colab Files panel).')

