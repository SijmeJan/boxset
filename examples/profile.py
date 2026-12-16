import pstats

p = pstats.Stats('khi_numba.prof')
#p.print_stats()
p.sort_stats(pstats.SortKey.CUMULATIVE).print_stats(10)

p.sort_stats(pstats.SortKey.TIME).print_stats(10)
