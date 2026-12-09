import math
import csv
import json
from pathlib import Path


class Evaluator:
    def __init__(self, f):
        self.f = f
        self.cache = {}

    def __call__(self, x):
        if x not in self.cache:
            self.cache[x] = self.f(x)
        return self.cache[x]

    def allowed(self, points, budget):
        return budget is None or len(self.cache) + len(set(points) - self.cache.keys()) <= budget - 1


def result(ev, a, b, history, reason, **extra):
    x = a + (b - a) / 2
    return dict(x=x, fx=ev(x), a=a, b=b, length=b-a,
                iterations=len(history), nf=len(ev.cache), reason=reason,
                history=history, **extra)


def start(f, a, b, eps, budget):
    if not a < b or eps <= 0 or (budget is not None and budget < 3):
        raise ValueError('Invalid interval, accuracy or budget')
    ev = Evaluator(f)
    ev(a)
    ev(b)
    return ev


def grid(f, a, b, eps, budget=None):
    if not a < b or eps <= 0 or (budget is not None and budget < 3):
        raise ValueError('Invalid interval, accuracy or budget')
    n = math.ceil((b-a)/eps)+1 if budget is None else budget-1
    if n > 100000:
        return dict(x=None, fx=None, a=None, b=None, length=None,
                    iterations=0, nf=0, reason='limit', history=[], nodes=n)
    if budget is None and n < 100000:
        n += 1
    ev = start(f, a, b, eps, budget)
    points = [a+(b-a)*i/(n-1) for i in range(n)]
    points[-1] = b
    j = min(range(n), key=lambda i: ev(points[i]))
    left, right = points[max(0,j-1)], points[min(n-1,j+1)]
    history = [dict(a=a,b=b,points=points, next_a=left,next_b=right,type='grid')]
    return result(ev,left,right,history,'accuracy' if right-left <= 2*eps else ('budget' if budget is not None else 'rounding'),nodes=n)


def record(history,a,b,c,d,fc,fd,left,right,kind):
    history.append(dict(a=a,b=b,c=c,d=d,fc=fc,fd=fd,next_a=left,next_b=right,type=kind))


def sequential(f,a,b,eps,budget=None,method='golden',delta=None):
    ev = start(f,a,b,eps,budget)
    history = []
    tau = (math.sqrt(5)-1)/2
    delta = eps/4 if delta is None else delta
    reason = 'accuracy'
    fib = [0,1,1]
    if method == 'fibonacci':
        if budget is None:
            while fib[-1] < (b-a)/eps or len(fib)<5:
                fib.append(fib[-1]+fib[-2])
        else:
            while len(fib)-1 < max(3,budget-2):
                fib.append(fib[-1]+fib[-2])
        m = len(fib)-1
    c = d = None
    while b-a > 2*eps:
        if method == 'dichotomy':
            c,d = a+(b-a)/2-delta,a+(b-a)/2+delta
        elif method == 'golden':
            if c is None: c = b-tau*(b-a)
            if d is None: d = a+tau*(b-a)
        else:
            if m < 3:
                reason = 'budget' if budget is not None else 'rounding'
                break
            if m == 3:
                mid = c if c is not None else d if d is not None else a+(b-a)/2
                c,d = mid,mid+min(eps/4,(b-a)/8)
            else:
                if c is None: c = a+(b-a)*fib[m-2]/fib[m]
                if d is None: d = a+(b-a)*fib[m-1]/fib[m]
        if not a < c < d < b:
            reason = 'rounding'; break
        if not ev.allowed([c,d],budget):
            reason = 'budget'; break
        fc,fd = ev(c),ev(d)
        left,right = (a,d) if fc <= fd else (c,b)
        record(history,a,b,c,d,fc,fd,left,right,method)
        a,b = left,right
        if method != 'dichotomy':
            if fc <= fd: c,d = None,c
            else: c,d = d,None
        if method == 'fibonacci': m -= 1
    return result(ev,a,b,history,reason)


def dichotomy(f,a,b,eps,budget=None,delta=None):
    return sequential(f,a,b,eps,budget,'dichotomy',delta)


def golden(f,a,b,eps,budget=None):
    return sequential(f,a,b,eps,budget,'golden')


def fibonacci(f,a,b,eps,budget=None):
    return sequential(f,a,b,eps,budget,'fibonacci')


def brent(f,a,b,eps,budget=None):
    ev = start(f,a,b,eps,budget)
    history=[]
    if b-a <= 2*eps:
        return result(ev,a,b,history,'accuracy')
    rho = (3-math.sqrt(5))/2
    x = w = v = a+rho*(b-a)
    if not ev.allowed([x],budget): return result(ev,a,b,history,'budget')
    fx = fw = fv = ev(x)
    previous = b-a
    reason = 'accuracy'
    while b-a > 2*eps:
        tol = max(eps/16, 4*math.ulp(x))
        u = None
        kind = 'golden'
        if len({x,w,v}) == 3:
            s1 = (fw-fx)/(w-x)
            s2 = (fv-fx)/(v-x)
            q = (s2-s1)/(v-w)
            if q > 0 and math.isfinite(q):
                candidate = x + ((w-x)-s1/q)/2
                if a+tol < candidate < b-tol and tol <= abs(candidate-x) < previous/2:
                    u = candidate; kind = 'parabolic'
        if u is None:
            u = x+rho*((b-x) if x < a+(b-a)/2 else (a-x))
            if abs(u-x)<tol: u = x+math.copysign(tol,u-x)
        if not a < u < b or u == x or u in ev.cache:
            u = x+0.5*((b-x) if b-x >= x-a else (a-x))
            kind = 'golden'
        if not a < u < b or u == x or u in ev.cache:
            reason = 'rounding'; break
        if not ev.allowed([u],budget): reason='budget'; break
        fu=ev(u)
        c,d,fc,fd=(x,u,fx,fu) if x<u else (u,x,fu,fx)
        left,right=(a,d) if fc<=fd else (c,b)
        record(history,a,b,c,d,fc,fd,left,right,kind)
        a,b=left,right
        previous=abs(u-x)
        if fu < fx or (fu == fx and u < x):
            v,fv=w,fw; w,fw=x,fx; x,fx=u,fu
        elif w==x or fu<=fw:
            v,fv=w,fw; w,fw=u,fu
        elif v==x or v==w or fu<=fv:
            v,fv=u,fu
    return result(ev,a,b,history,reason)


C,R = 0.37,0.4

FUNCTIONS = {
    'f1': (lambda x:x,-2,-2,-2),
    'f2': (lambda x:-x,2,2,-2),
    'f3': (lambda x:(x-C)**2,C,C,0),
    'f4': (lambda x:abs(x-C),C,C,0),
    'f5': (lambda x:(x-C)**4,C,C,0),
    'f6': (lambda x:max(abs(x-C)-R,0)**2,C-R,C+R,0),
    'f0': (lambda x:1,-2,2,1),
    'edge': (lambda x:(x-2)**2,2,2,0),
    'g': (lambda x:min((x-1.2)**2,(x+0.8)**2+0.15),1.2,1.2,0)
}

METHODS = {
    'grid': grid,
    'dichotomy': dichotomy,
    'golden': golden,
    'fibonacci': fibonacci,
    'brent': brent
}


def experiments(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        'axes.unicode_minus': False,
        'axes.formatter.use_mathtext': False
    })

    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    histories={}

    def run(group,name,method,eps=1e-4,budget=None,a=-2,b=2,A=1,B=0):
        f,l,r,fmin=FUNCTIONS[name]
        fun=(lambda x:A*f(x)+B) if group=='scale' else f
        res=METHODS[method](fun,a,b,eps,budget)
        x=res['x']
        key=f'{group}/{name}/{method}/{eps}/{budget}/{a}/{A}/{B}'
        histories[key]=res['history']
        row=dict(group=group,function=name,method=method,eps=eps,budget=budget,A=A,B=B,start_a=a,start_b=b,
                 **{k:v for k,v in res.items() if k!='history'})
        row.update(ex=None if x is None else max(l-x,x-r,0),ef=None if x is None else f(x)-fmin,
                   scaled_ef=None if x is None else res['fx']-(A*fmin+B))
        if x is not None:
            assert budget is None or res['nf']<=budget
            assert res['reason']!='accuracy' or res['length']<=2*eps
        rows.append(row)
        return row,res['history']

    methods=list(METHODS)[:4]
    lengths={}

    for m in methods[1:]:
        _,h=run('length','f3',m)
        lengths[m]=[4]+[s['next_b']-s['next_a'] for s in h]

    for name in ['f1','f2','f3','f4','f5','f6']:
        for eps in [1e-2,1e-4,1e-6]:
            for m in methods:
                run('accuracy',name,m,eps)

    for name in ['f0','edge']:
        for m in methods:
            run('edge',name,m)

    for name in ['f3','f6']:
        for n in [10,20,40]:
            for m in methods:
                run('budget',name,m,1e-12,n)

    for a in [-2,0.5]:
        for m in methods:
            run('nonunimodal','g',m,a=a)

    for name in ['f3','f5']:
        for A in [1e-12,1,1e12]:
            for B in [0,1e16]:
                run('scale',name,'golden',1e-6,A=A,B=B)

    for name in ['f3','f4','f5']:
        for eps in [1e-4,1e-6]:
            for m in ['golden','brent']:
                run('brent',name,m,eps)

    fields=list(dict.fromkeys(k for row in rows for k in row))

    with (out/'results.csv').open('w',newline='',encoding='utf-8-sig') as file:
        writer=csv.DictWriter(file,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    (out/'history.json').write_text(
        json.dumps(histories,ensure_ascii=False),
        encoding='utf-8'
    )

    def save(name):
        from matplotlib.ticker import FuncFormatter
        ax = plt.gca()

        for axis, scale in [(ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())]:
            if scale in ('log', 'symlog'):
                def tick(v, pos):
                    if v == 0:
                        return '0'
                    p = math.log10(abs(v))
                    return ('-' if v < 0 else '') + '10^' + str(round(p)) if abs(p-round(p)) < 1e-8 else f'{v:g}'

                axis.set_major_formatter(FuncFormatter(tick))

        plt.grid(alpha=.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out/(name+'.png'),dpi=145)
        plt.close()

    labels={
        'grid':'Сетка',
        'dichotomy':'Дихотомия',
        'golden':'Золотое сечение',
        'fibonacci':'Фибоначчи'
    }

    for ratios in [False,True]:
        plt.figure(figsize=(7,3.8))

        for m,ls in lengths.items():
            values=[y/x for x,y in zip(ls,ls[1:])] if ratios else ls
            plt.plot(range(len(values)),values,'.-',label=labels[m])

        if not ratios:
            plt.yscale('log')

        plt.xlabel('k')
        plt.ylabel('L(k+1)/L(k)' if ratios else 'L(k)')
        save('ratios' if ratios else 'lengths')

    for name in ['f1','f2','f3','f4','f5','f6']:
        plt.figure(figsize=(7,3.8))

        for m in methods:
            rs=[r for r in rows if r['group']=='accuracy' and r['function']==name and r['method']==m]
            plt.loglog([r['eps'] for r in rs],[r['nf'] or r['nodes'] for r in rs],'.-',label=labels[m])

            for r in rs:
                if r['reason']=='limit':
                    plt.scatter(r['eps'],r['nodes'],marker='x',color='black',zorder=5)

        plt.xlabel('eps_x (x = теоретическая сетка)')
        plt.ylabel('Nf')
        save('accuracy_'+name)

        if name not in ('f3','f6'):
            continue

        for metric in ['length','ex','ef']:
            plt.figure(figsize=(7,3.8))

            for m in methods:
                rs=[r for r in rows if r['group']=='budget' and r['function']==name and r['method']==m]
                plt.plot([r['nf'] for r in rs],[r[metric] for r in rs],'.-',label=labels[m])

            plt.yscale('symlog',linthresh=1e-12)
            plt.xlabel('Nf')
            plt.ylabel(metric)
            save(metric+'_'+name)

    for a in [-2,0.5]:
        plt.figure(figsize=(7,3.5))
        xs=[a+(2-a)*i/1000 for i in range(1001)]

        plt.plot(xs,[FUNCTIONS['g'][0](x) for x in xs],label='g(x)')
        plt.xlabel('x')
        plt.ylabel('g(x)')
        save('g_full' if a==-2 else 'g_right')

    return rows,histories


if __name__=='__main__':
    rows,histories=experiments(Path(__file__).parent/'output')
    print(f'Completed {len(rows)} experiments. Results: output/')
