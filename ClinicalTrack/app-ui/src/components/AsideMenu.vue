<script setup>
import { useRoute } from 'vue-router'
import { Menu as IconMenu, User, UserFilled, Tools } from '@element-plus/icons-vue'

const route = useRoute()
</script>

<template>
  <div class="aside-container">
    <!-- Logo区域 -->
    <div class="logo">
      <el-icon :size="24" color="#409EFF"><Monitor /></el-icon>
      <span class="logo-text">ClinicalTrack</span>
    </div>

    <el-menu
      active-text-color="#409EFF"
      background-color="#304156"
      text-color="#fff"
      :default-active="route.path"
      router
      class="el-menu-vertical"
    >
      <!-- 3. 修改 index 为你在 router 里配置的 path -->

      <!-- 跳转到 /dashboard -->
      <el-menu-item index="/dashboard">
        <el-icon><IconMenu /></el-icon>
        <span>随访管理</span>
      </el-menu-item>

      <el-menu-item index="/patient">
          <el-icon><UserFilled /></el-icon>
          <span>患者档案</span>
      </el-menu-item>

      <el-sub-menu index="2">
        <template #title>
          <el-icon><Tools /></el-icon>
          <span> 系统管理</span>
        </template>
        <!-- 跳转到 /user -->
        <el-menu-item index="/user">用户列表</el-menu-item>
      </el-sub-menu>

    </el-menu>
  </div>
</template>

<style scoped>
.aside-container {
  height: 100%;
  background-color: #304156;
  overflow: hidden; /* 防止菜单溢出 */
}

.logo {
  height: 60px;
  display: flex;
  align-items: center;
  justify-content: center;
  background-color: #2b3a4d;
  color: #fff;
  font-weight: bold;
  font-size: 18px;
}

.logo-text {
  margin-left: 10px;
}

.el-menu-vertical {
  border-right: none; /* 去掉 Element 默认的右边框 */
}
</style>
