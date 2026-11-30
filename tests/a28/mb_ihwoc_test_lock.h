/* Test shim (A28): the k_spinlock API the Zephyr IHWOC pool helper uses
 * (generate_skeleton._IHWOC_ZEPHYR_HELPER), on a pthread mutex, so a host or
 * spike/pk test can compile that helper with -DMB_IHWOC_POOL_TEST. */
#pragma once
#include <pthread.h>
struct k_spinlock { pthread_mutex_t m; int init; };
typedef int k_spinlock_key_t;
static pthread_mutex_t mb_test_spin_guard_ = PTHREAD_MUTEX_INITIALIZER;
static inline k_spinlock_key_t k_spin_lock(struct k_spinlock *l)
{
    pthread_mutex_lock(&mb_test_spin_guard_);
    if (!l->init) { pthread_mutex_init(&l->m, NULL); l->init = 1; }
    pthread_mutex_unlock(&mb_test_spin_guard_);
    pthread_mutex_lock(&l->m);
    return 0;
}
static inline void k_spin_unlock(struct k_spinlock *l, k_spinlock_key_t k)
{
    (void)k;
    pthread_mutex_unlock(&l->m);
}
