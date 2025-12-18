<script setup>
import Layout from './Layout.vue' // 引入布局组件

</script>

<template>
  <!-- 使用布局包裹内容 -->
  <Layout>
    <!-- 这里面的内容会自动填充到 Layout 的 <slot> 里 -->
  </Layout>
</template>
