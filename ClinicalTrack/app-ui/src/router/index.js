import { createRouter, createWebHistory } from 'vue-router'
import Layout from '@/view/Layout.vue'

const router = createRouter({
  history: createWebHistory(import.meta.env.BASE_URL),
  routes: [
    {
      path: '/',
      name: 'root',
      component: Layout, // 1. 根路径加载 Layout
      redirect: '/dashboard', // 默认跳转到控制台
      children: [
        // 2. 这里配置子路由，它们会显示在 Layout 的 <router-view> 里
        {
          path: 'dashboard',
          name: 'Dashboard',
          component: () => import('../view/Dashboard.vue'),
        },
        {
          path: 'user',
          name: 'User',
          component: () => import('../view/UserManage.vue'),
        },
        {
          path: 'patient',
          name: 'Patient',
          component: () => import('../view/PatientManagement.vue'),
        },
      ],
    },
  ],
})

export default router
