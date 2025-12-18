<script setup>
import { Bell, ArrowDown, Fold } from '@element-plus/icons-vue'
</script>

<template>
  <div class="header-container">
    <div class="header-left">
      <!-- 这里可以放折叠按钮或者面包屑 -->
      <el-icon class="collapse-btn" :size="20"><Fold /></el-icon>
      <span class="breadcrumb">首页 / 控制台</span>
    </div>

    <div class="header-right">
      <el-badge :value="5" class="icon-item">
        <el-icon :size="20"><Bell /></el-icon>
      </el-badge>

      <el-dropdown>
        <span class="avatar-link">
          <el-avatar
            :size="32"
            src="https://cube.elemecdn.com/0/88/03b0d39583f48206768a7534e55bcpng.png"
          />
          <span class="username">管理员</span>
          <el-icon><ArrowDown /></el-icon>
        </span>
        <template #dropdown>
          <el-dropdown-menu>
            <el-dropdown-item>个人中心</el-dropdown-item>
            <el-dropdown-item divided>退出登录</el-dropdown-item>
          </el-dropdown-menu>
        </template>
      </el-dropdown>
    </div>
  </div>
</template>

<style scoped>
.header-container {
  height: 60px;
  background-color: #fff;
  border-bottom: 1px solid #dcdfe6;
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0 20px;
}

.header-left {
  display: flex;
  align-items: center;
}

.collapse-btn {
  margin-right: 15px;
  cursor: pointer;
  color: #606266;
}

.header-right {
  display: flex;
  align-items: center;
}

.icon-item {
  margin-right: 25px;
  cursor: pointer;
}

.avatar-link {
  display: flex;
  align-items: center;
  cursor: pointer;
  color: #606266;
}

.username {
  margin: 0 8px;
  font-size: 14px;
}
</style>
