from time import perf_counter
from math import log
from pathlib import Path
import csv

K = 500


def modpow_naive(a, y, b):
    value = 1
    for _ in range(y):
        value = value * a % b
    return value


def count_naive(a: int, b: int, c: int) -> int:
    return sum(modpow_naive(a, y, b) == c for y in range(b))


def count_fastpow(a: int, b: int, c: int) -> int:
    return sum(pow(a, y, b) == c for y in range(b))


def count_iter(a: int, b: int, c: int) -> int:
    value = 1
    count = 0
    for y in range(b):
        if value == c:
            count += 1
        if y != b - 1:
            value = value * a % b
    return count


def sparse_y(b):
    return {i * (b - 1) // (K - 1) for i in range(K)}


def count_sp_naive(a: int, b: int, c: int) -> int:
    return sum(modpow_naive(a, y, b) == c for y in sparse_y(b))


def count_sp_fastpow(a: int, b: int, c: int) -> int:
    return sum(pow(a, y, b) == c for y in sparse_y(b))


def count_sp_iter(a: int, b: int, c: int) -> int:
    ys = sparse_y(b)
    value = 1
    count = 0
    for y in range(b):
        if y in ys and value == c:
            count += 1
        if y != b - 1:
            value = value * a % b
    return count


def perturbations(a, b, c):
    for step in (-1, 1):
        yield f'a{step:+d}', ((a + step) % b, b, c)
        yield f'c{step:+d}', (a, b, (c + step) % b)
        new_b = b + step
        if new_b >= 2:
            yield f'b{step:+d}', (a % new_b, new_b, c % new_b)


def sensitivity(p, q, count=count_iter):
    relative_p = max(abs(new - old) / max(abs(old), 1)
                     for old, new in zip(p, q))
    if relative_p == 0:
        return None
    n = count(*p)
    return abs(count(*q) - n) / max(n, 1) / relative_p


def condition(p, count=count_iter):
    values = [sensitivity(p, q, count) for _, q in perturbations(*p)]
    return max((s for s in values if s is not None), default=0)


def timed(func, a, b, c):
    start = perf_counter()
    result = func(a, b, c)
    elapsed = perf_counter() - start
    if elapsed < 0.02:
        repeats = min(1000, max(2, int(0.03 / max(elapsed, 1e-9))))
        start = perf_counter()
        for _ in range(repeats):
            func(a, b, c)
        elapsed = (perf_counter() - start) / repeats
    return result, elapsed


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(map(str, headers)) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def fmt(value):
    return f'{value:.6g}'


def slope(xs, ys):
    x, y = [log(v) for v in xs], [log(v) for v in ys]
    mx, my = sum(x) / len(x), sum(y) / len(y)
    return sum((i - mx) * (j - my) for i, j in zip(x, y)) / sum((i - mx)**2 for i in x)


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    out = Path(__file__).resolve().parent
    report = ['# Лабораторная работа 1. Число обусловленности и чувствительность',
              'Модель: N(a,b,c) - число y от 0 до b-1, для которых a^y mod b = c. Считаем 0^0 = 1. Python, matplotlib только для графиков.']
    full = [count_naive, count_fastpow, count_iter]
    sparse = [count_sp_naive, count_sp_fastpow, count_sp_iter]
    checks = [(2,7,4,2), (2,7,3,0), (3,11,1,1), (0,7,0,1), (0,7,1,1)]
    rows = []
    for a,b,c,expected in checks:
        results = [f(a,b,c) for f in full]
        solutions = [y for y in range(b) if pow(a,y,b) == c]
        assert len(set(results)) == 1 and results[0] == len(solutions)
        rows.append((a,b,c,expected,*results,', '.join(map(str,solutions)) or 'нет'))
    report += ['## 1. Проверка корректности', table(['a','b','c','ТЗ','naive','fastpow','iter','y'],rows),
               'В ТЗ две ошибки: 3^0, 3^5 и 3^10 дают 1 по модулю 11; 0^y = 0 для y=1,...,6. Правильные ответы 3 и 6. Все три реализации совпадают.']
    for b in range(2,16):
        for a in range(b):
            for c in range(b):
                assert len({f(a,b,c) for f in full+sparse}) == 1
    report += ['Дополнительно все шесть функций совпали на всех точках при 2 <= b <= 15: здесь Y(b) содержит весь диапазон.',
               '## 2. Сложность', table(['Алгоритм','Полный диапазон','Разреженный диапазон'],[
                   ('naive','b(b-1)/2 = O(b^2)','sum y = O(kb)'),('fastpow','O(b log b)','O(k log b)'),('iter','b-1 = O(b)','b-1 = O(b)')]),
               'Двоичное возведение требует O(log(y+1)) модульных умножений на показатель (y=0 обрабатывается отдельно). '
               'В разреженном наборе при b >= k сумма показателей примерно k(b-1)/2 (погрешность округления менее k). '
               'Проверка принадлежности Y через set имеет среднюю стоимость O(1). Итеративный алгоритм выигрывает на полном диапазоне, '
               'но проигрывает fastpow при b >> k log b. Оценки считают модульные умножения, а не битовую сложность больших целых.']
    print('Full benchmark',flush=True)
    bs = [100,300,1000,3000,10000]
    times = [[],[],[]]
    for b in bs:
        results = [timed(f,2,b,1) for f in full]
        assert len({r for r,t in results}) == 1
        for i,(_,t) in enumerate(results):
            times[i].append(t)
    report += ['## 3. Время полного диапазона (секунды, a=2, c=1)',
               table(['b','naive','fastpow','iter'],[(b,*(fmt(t[i]) for t in times)) for i,b in enumerate(bs)]),
               'Наклоны log-log (линейная регрессия по логарифмам): '+', '.join(f'{f.__name__}: {slope(bs,t):.3f}' for f,t in zip(full,times))+'.',
               f'При b=10000 naive медленнее iter в {times[0][-1]/times[2][-1]:.1f} раза. '
               f'Оценка naive при b=100000: {times[0][-1]*100:.3g} с (квадратичный рост); замер не проводится по ТЗ. '
               'pow реализован на C в CPython и имеет меньшую константу, но не O(1). Ожидаемые наклоны: около 2, немного больше 1 для b log b, около 1. '
               'Фактические наклоны зависят от среды, накладных расходов и размеров чисел.',
               '![Время полного диапазона](full_time.png)']
    for f,t in zip(full,times):
        plt.loglog(bs,t,'o-',label=f.__name__)
    plt.xlabel('b'); plt.ylabel('Время, с'); plt.legend(); plt.grid(True,which='both',alpha=.3)
    plt.tight_layout(); plt.savefig(out/'full_time.png',dpi=160); plt.close()

    print('Sensitivity experiments',flush=True)
    report += ['## 4. Чувствительность и обусловленность',
               'S = (|N(q)-N(p)| / max(N(p),1)) / max_i(|q_i-p_i| / max(|p_i|,1)). kappa_lab = max S по допустимым соседям. '
               'Используется фактическая разность координат после приведения по модулю; при b=2 уменьшение b запрещено. Нулевой знаменатель пропускается.']
    changes = {name: [] for name in ('a-1','a+1','b-1','b+1','c-1','c+1')}
    for b in (7,11,13,17):
        for a in (2,3,5):
            for c in range(b):
                p = (a,b,c)
                n = count_iter(*p)
                for name,q in perturbations(*p):
                    changes[name].append((*p,*q,n,count_iter(*q)))
    with (out/'perturbations.csv').open('w',newline='',encoding='utf-8-sig') as file:
        writer = csv.writer(file,delimiter=';')
        writer.writerow(['change','a','b','c','a_new','b_new','c_new','N','N_new'])
        for name,rows in changes.items():
            writer.writerows((name,*row) for row in rows)
    report += ['### 4.1. Таблицы возмущений','Полные таблицы для всех c, всех заданных a и b и шести возмущений находятся в `perturbations.csv`. Ниже по три примера изменения N для каждого направления.']
    for name in ('c+1','a-1','a+1','b-1','b+1','c-1'):
        rows = [r for r in changes[name] if r[-2]!=r[-1]][:3]
        report += [f'**{name}**',table(['a','b','c','a_new','b_new','c_new','N','N_new'],rows)]
    report += ['Изменение b потенциально опаснее: изменяются одновременно модуль и количество проверяемых y, '
               'а также могут измениться a и c при приведении по новому модулю. Это не означает, что для каждой точки S по b больше, чем по a или c.']
    points = [(2,7,0),(2,7,1),(2,7,2),(2,7,3),(2,7,4),(3,11,1),(3,11,2),(5,13,1),(5,17,1),(0,7,0)]
    rows = [(p,count_iter(*p),condition(p)) for p in points]
    report += ['### 4.2. Десять точек',table(['p','N','kappa_lab'],[(p,n,fmt(k)) for p,n,k in rows]),
               f'Максимум среди выбранных (p, N, kappa): {max(rows,key=lambda row:row[2])}. '
               f'Сравнение: (2,7,1), N={count_iter(2,7,1)}, kappa={fmt(condition((2,7,1)))}; '
               f'(2,7,3), N=0, kappa={fmt(condition((2,7,3)))}. Нулевой N не означает нулевую чувствительность.']
    examples = []
    for b in (7,11,13,17):
        for a in (2,3,5):
            for c in range(b):
                p = (a,b,c)
                if len(examples)>=3 or count_iter(*p):
                    continue
                for _,q in perturbations(*p):
                    if count_iter(*q):
                        examples.append((p,q,0,count_iter(*q),'+inf',fmt(sensitivity(p,q))))
                        break
    report += ['### 4.3. Переход от N=0 к N>0',table(['p','p_new','N','N_new','Строгая S','Регуляризованная S'],examples),
               'В строгой формуле положительное |delta_N| делится на нулевой N; в расширенном смысле S=+inf, а в вещественных числах выражение не определено. Регуляризация заменяет ноль на 1.']
    # One histogram of residues per (a,b), equivalent to count_iter for every c.
    # Include b=51 because it is a valid neighbour of b=50.
    counts = {}
    for b in range(2,52):
        for a in range(b):
            ns = [0]*b
            value = 1
            for _ in range(b):
                ns[value] += 1
                value = value*a % b
            for c,n in enumerate(ns):
                counts[a,b,c] = n
    def lookup(a,b,c):
        return counts[a,b,c]
    distribution = [0]*51
    fractions = []
    max_k = -1
    best = None
    stable = None
    for b in range(2,51):
        changed = 0
        for a in range(b):
            for c in range(b):
                p = (a,b,c)
                distribution[lookup(*p)] += 1
                kappa = condition(p,lookup)
                if kappa>max_k:
                    max_k,best = kappa,p
                if kappa>0:
                    changed += 1
                elif b>=3 and stable is None:
                    stable = p
        fractions.append(changed/b**2)
    report += ['### 4.4. Перебор при b <= 50',
               f'Всего точек: {sum(distribution)}; N=0: {distribution[0]}; N>=2: {sum(distribution[2:])}. '
               f'Максимум kappa_lab={fmt(max_k)} в точке {best}, N={lookup(*best)}. '
               f'Устойчивая при всех шести возмущениях точка: {stable}, N={lookup(*stable)}, kappa_lab=0.',
               'Для графика доли точек считается доля p, у которых существует хотя бы один допустимый сосед с N_new!=N. '
               'Значения N предварительно вычислены одним проходом по y для каждой пары (a,b), включая b=51 для соседей.',
               '![Распределение N](distribution.png)','![Доля неустойчивых точек](sensitivity.png)']
    plt.bar(range(len(distribution)),distribution)
    plt.xlabel('N'); plt.ylabel('Количество точек'); plt.tight_layout(); plt.savefig(out/'distribution.png',dpi=160); plt.close()
    plt.plot(range(2,51),fractions,'o-',markersize=3)
    plt.xlabel('b'); plt.ylabel('Доля точек с изменением N'); plt.ylim(0,1.05); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(out/'sensitivity.png',dpi=160); plt.close()

    print('Sparse benchmark',flush=True)
    report += ['## 5. Разреженная модель (k=500)','Y(b) = {floor(i(b-1)/499): i=0,...,499}. '
               'Используется множество, поэтому при b<500 дубликаты удаляются, а при b>=500 размер ровно 500.']
    rows = []
    for b in (1000,10000,100000):
        for a,c in ((2,1),(3,2),(0,0)):
            results = [f(a,b,c) for f in sparse]
            assert len(set(results))==1
            rows.append((a,b,c,*results))
    report += ['### 5.1. Проверка совпадения',table(['a','b','c','naive','fastpow','iter'],rows),
               '### 5.2. Время (секунды, a=2, c=1)']
    last = [None]*3
    rows = []
    for b in (10**3,10**5,10**7,10**9,10**12,10**15):
        row = [b]
        results = []
        for i,f in enumerate(sparse):
            estimate = last[i][1]*b/last[i][0] if last[i] else 0
            if i!=1 and estimate>60:
                row.append(f'не выполнять (~ {fmt(estimate)} с)')
                continue
            n,t = timed(f,2,b,1)
            last[i] = (b,t)
            row.append(fmt(t))
            results.append(n)
        assert len(set(results))==1
        rows.append(row)
        print(row,flush=True)
    report += [table(['b','naive','fastpow','iter'],rows),
               'Оценки основаны на последнем фактическом замере каждого линейного по b алгоритма: T(b) ~ T(b0)*b/b0. '
               'Ячейки с прогнозом более 60 с не запускаются. Все остальные значения измерены. '
               'На больших b цена модульного умножения может вырасти, поэтому прогноз ориентировочный.',
               '### 5.3. Обусловленность разреженной модели (выбраны a=2, c=1)']
    rows = []
    for b in (10**6,10**9,10**12):
        p = (2,b,1)
        values = {name:sensitivity(p,q,count_sp_fastpow) for name,q in perturbations(*p)}
        rows.append((b,count_sp_fastpow(*p),*(fmt(values[name]) for name in ('a-1','a+1','b-1','b+1','c-1','c+1')),fmt(condition(p,count_sp_fastpow))))
    report += [table(['b','Nsp','S(a-1)','S(a+1)','S(b-1)','S(b+1)','S(c-1)','S(c+1)','kappa_lab'],rows),
               'Сравниваем kappa по последнему столбцу. При a=2, c=1 изменение a на 1 в сторону 1 приводит к Nsp=500, '
               'так как все степени единицы равны единице. Малые относительные изменения b могут давать особенно большие S, если Nsp меняется.',
               '### 5.4. Проверка последнего утверждения ТЗ',
               'Утверждение "Nsp(a,10^12,1)=1 для любого a" неверно. y=0 входит в Y, поэтому Nsp>=1. '
               'Но для a=1 все 500 показателей подходят: Nsp=500. Для a=2 положительные степени чётны и не могут '
               'дать остаток 1 по чётному модулю, поэтому Nsp=1.',
               '## Вывод','На полном диапазоне итеративный алгоритм требует O(b) модульных умножений, '
               'а на разреженном эффективнее двоичное возведение в степень при больших b. '
               'Чувствительность дискретной модели определяется конечными возмущениями, а не производными; '
               'регуляризация позволяет сравнивать точки с нулевым числом решений. Времена зависят от компьютера.']
    assert count_sp_fastpow(1,10**12,1)==500
    assert count_sp_fastpow(2,10**12,1)==1
    (out/'REPORT.md').write_text('\n\n'.join(report)+'\n',encoding='utf-8')
    print('Done:',out,flush=True)


if __name__ == '__main__':
    main()
