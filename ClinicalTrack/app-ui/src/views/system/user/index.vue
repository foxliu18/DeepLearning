<script setup lang="ts">
import PureTable from "@pureadmin/table";
import {onMounted, ref} from "vue";
import {getUserList, UserList} from "@/api/user";

const tableData = ref([])
const loading = ref(false) // 建议加个 loading 状态

onMounted(() => {
  const params = {
    pageNum: 1,
    pageSize: 10,
    username: ''
  }
  getUserList(params).then(res => {
    console.log(res)
    tableData.value = res.items;
  })
})
const tableRowClassName = ({ rowIndex }: { rowIndex: number }) => {
  if (rowIndex === 1 || rowIndex === 5) {
    return "pure-warning-row";
  } else if (rowIndex === 3 || rowIndex === 7) {
    return "pure-success-row";
  }
  return "";
};

const columns: TableColumnList = [
  {
    label: "姓名",
    prop: "username",
    width: "100"
  },
  {
    label: "邮箱",
    prop: "email",
    width: "260"
  },
  {
    label: "角色",
    prop: "roll",
    width: "100"
  },
  {
    label: "权限",
    prop: "property",
    width: "100"
  },
  {
    label: "状态",
    prop: "status",
    width: "100"
  },
  {
    label: "上次登录时间",
    prop: "last_login",
  },
  {
    label: "操作",
    width: "120",
    fixed: "right",
    slot: "operation"
  }
];
</script>

<template>
<pure-table
    v-loading="loading"
    :data="tableData"
    :columns="columns"
    :row-class-name="tableRowClassName"
    border
  />
</template>

<style>
/* 此处样式会在全局都生效，上面 tableRowClassName 函数返回的值也就是类名必须在全局中唯一，避免样式突出 */
.pure-warning-row {
  --el-table-tr-bg-color: var(--el-color-warning-light-9);
}

.pure-success-row {
  --el-table-tr-bg-color: var(--el-color-success-light-9);
}
</style>
