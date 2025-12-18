<script setup>
// 引入拆分出去的组件
import AsideMenu from '@/components/AsideMenu.vue'
import TopHeader from '@/components/TopHeader.vue'
</script>

<template>
  <el-container class="layout-wrapper">
    <el-aside width="220px">
      <AsideMenu />
    </el-aside>

    <el-container>
      <el-header style="padding: 0;">
        <TopHeader />
      </el-header>

      <el-main class="main-body">
        <!-- ❌ 删除原来的 slot -->
        <!-- <slot></slot> -->

        <!-- ✅ 换成这个！子路由页面（Dashboard, UserManage）会在这里显示 -->
        <router-view />

      </el-main>
    </el-container>
  </el-container>
</template>

<style scoped>
.layout-wrapper {
  height: 100vh; /* 占满全屏 */
  width: 100vw;
}

.main-body {
  background-color: #f0f2f5; /* 灰色背景，突出内容卡片 */
  padding: 20px;
}
</style>
